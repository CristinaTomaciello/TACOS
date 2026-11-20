"""
Inference time of the FINAL GLiNER2.5 pipeline on the ACOS test set
(Stage 1 relations + entities -> candidates relation ∪ Cartesian -> GLiNER2.5-Decide _s1neg -> quadruples).
Cluster version of timing_pipeline_gliner25_s1neg.ipynb: identical logic, only paths/args change.

    python time_pipeline_gliner25.py --domain restaurant
    python time_pipeline_gliner25.py --domain laptop

Output: <BASE>/pipeline_gliner25/results_timing/<domain>/timing_end_to_end_final_cart_s1neg_<GPU>_<date>.json
Checks: Stage 1 relation pairs identical to the saved ones; ACOS F1 identical to the final report.
"""
import argparse
import collections
import datetime
import importlib.metadata as importlib_metadata
import importlib.util
import itertools
import json
import re
import time

import numpy as np
import torch
from gliner2 import AutoExtractor

from common_timing import BASE, gpu_name, gpu_tag, require

p = argparse.ArgumentParser()
p.add_argument("--domain", choices=["restaurant", "laptop"], required=True)
p.add_argument("--reps", type=int, default=3)
p.add_argument("--warmup", type=int, default=8)
args = p.parse_args()
DOMAIN, SEED, N_REPEATS, WARMUP_SENTENCES = args.domain, 42, args.reps, args.warmup

if importlib_metadata.version("gliner2") != "2.0.0":
    print("WARNING: gliner2", importlib_metadata.version("gliner2"), "(models trained with 2.0.0)")

HIER = DOMAIN == "laptop"
device = torch.device("cuda")

PIPE = BASE / "pipeline_gliner25"
DATA = PIPE / "data" / DOMAIN
STEP2 = DATA / ("step2_decide_hier" if HIER else "step2_decide")
GOLD_TEST = DATA / "step1" / "gold_test_canonical.jsonl"
S1_META_PATH = DATA / "step1" / "schema_metadata.json"
S2_SCHEMA_PATH = STEP2 / "schema_step2.json"
S1_RUN = PIPE / "results_step1" / DOMAIN / f"seed_{SEED}"
S2_RUN = PIPE / "results_step2" / DOMAIN / (f"seed_{SEED}_hier_splittasks_s1neg" if HIER else f"seed_{SEED}_splittasks_s1neg")
PIPE_RUN = PIPE / "results_pipeline_full" / DOMAIN / (f"seed_{SEED}_hier_cart_s1neg" if HIER else f"seed_{SEED}_cart_s1neg")
ACOS_REPORT_PATH = BASE / "common" / "acos_report.py"
OUT_DIR = PIPE / "results_timing" / DOMAIN
OUT_DIR.mkdir(parents=True, exist_ok=True)
require(GOLD_TEST, S1_META_PATH, S2_SCHEMA_PATH, S1_RUN / "training" / "best", S1_RUN / "dev" / "selection.json",
        S2_RUN / "training" / "best", PIPE_RUN / "test" / "reports.json", ACOS_REPORT_PATH)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


gold = read_jsonl(GOLD_TEST)
N = len(gold)

S1_TH = float(json.load(open(S1_RUN / "dev" / "selection.json", encoding="utf-8"))["selected_threshold"])
_rep = json.load(open(PIPE_RUN / "test" / "reports.json", encoding="utf-8"))
LINKED_TH, LINKED_CART_TH = float(_rep["threshold"]), float(_rep["threshold_cart"])

s1_meta = json.load(open(S1_META_PATH, encoding="utf-8"))
S1_PREFIX, S1_ENTS, S1_REL = s1_meta["input_prefix"], list(s1_meta["entity_labels"]), s1_meta["relation_labels"][0]
s2 = json.load(open(S2_SCHEMA_PATH, encoding="utf-8"))
TASKS = s2["tasks"]
ASP_B, ASP_E = s2["markers"]["aspect"]
OPI_B, OPI_E = s2["markers"]["opinion"]
ASP_NULL, OPI_NULL = s2["asp_null"], s2["opi_null"]
PREFIX_TOKENS = s2["input_prefix"].split()
if HIER:
    SEP = s2["category_separator"]
    ALLOWED = {e: list(a) for e, a in s2["allowed_combinations"].items()}
CLS_TASKS = ("entity", "attribute", "sentiment") if HIER else ("category", "sentiment")
_tc = S2_RUN / "training_config.json"
S2_MAX_LEN = ((json.load(open(_tc, encoding="utf-8")).get("effective") or {}).get("max_len", 256)) if _tc.exists() else 256
S1_MAX_LEN, S1_BS, S2_BS, MAX_COMBOS = 256, 16, (8 if HIER else 32), 32


def _txt(x):
    if x is None or isinstance(x, str):
        return x
    if isinstance(x, dict):
        return next((_txt(x[k]) for k in ("text", "value", "label", "surface") if k in x), None)
    if isinstance(x, (tuple, list)) and x:
        return _txt(x[0])
    return None


def _pair(it):
    if isinstance(it, dict):
        for hk, tk in (("head", "tail"), ("source", "target"), ("subject", "object"), ("aspect", "opinion")):
            if hk in it and tk in it:
                return _txt(it[hk]), _txt(it[tk])
    if isinstance(it, (tuple, list)):
        if it and isinstance(it[0], (tuple, list)) and len(it[0]) == 2:
            return _txt(it[0][0]), _txt(it[0][1])
        if len(it) >= 2:
            return _txt(it[0]), _txt(it[1])
    raise ValueError(f"unrecognised relation: {it!r}")


def _canon(s):
    core = re.sub(r"[\[\]\s]", "", s)
    return ASP_NULL if core == "ASP-NULL" else OPI_NULL if core == "OPI-NULL" else s


def _norm(x, null_marker):
    if x is None:
        return None
    x = " ".join(str(x).split())
    return None if x in ("", "null", null_marker, null_marker.strip("[]")) else x


def stage1(m, sch, recs):
    with torch.no_grad():
        raw = m.batch_extract([S1_PREFIX + r["text"] for r in recs], sch, batch_size=S1_BS, threshold=S1_TH,
                              max_len=S1_MAX_LEN, include_confidence=False, include_spans=False)
    out = []
    for res in raw:
        rel = res.get("relation_extraction", res.get("relations", []))
        items = rel.get(S1_REL, []) if isinstance(rel, dict) else rel
        cand = {}
        for h, t in map(_pair, items):
            if h is None or t is None:
                continue
            cand[(_norm(_canon(" ".join(h.split())), ASP_NULL), _norm(_canon(" ".join(t.split())), OPI_NULL))] = "rel"
        ents = res.get("entities") or {}
        A = {_norm(_canon(" ".join(t.split())), ASP_NULL) for t in map(_txt, ents.get("aspect") or []) if t} | {None}
        O = {_norm(_canon(" ".join(t.split())), OPI_NULL) for t in map(_txt, ents.get("opinion") or []) if t} | {None}
        for a in A:
            for o in O:
                if a is None and o is None:
                    continue
                cand.setdefault((a, o), "cart")
        out.append(cand)
    return out


def mark_input(tokens, a_ts, o_ts):
    toks = list(PREFIX_TOKENS) + list(tokens)
    off = len(PREFIX_TOKENS)
    a_pos = (0, 1) if a_ts is None else (a_ts[0] + off, a_ts[1] + off)
    o_pos = (1, 2) if o_ts is None else (o_ts[0] + off, o_ts[1] + off)
    opens, closes = collections.defaultdict(list), collections.defaultdict(list)
    opens[a_pos[0]].append(ASP_B); closes[a_pos[1] - 1].append(ASP_E)
    opens[o_pos[0]].append(OPI_B); closes[o_pos[1] - 1].append(OPI_E)
    out = []
    for i, w in enumerate(toks):
        out.extend(opens.get(i, []))
        out.append(w)
        out.extend(sorted(closes.get(i, []), key=lambda m: 0 if m == OPI_E else 1))
    return " ".join(out)


def occurrences(tokens, phrase):
    pt = phrase.split(); n = len(pt)
    hits = [(i, i + n) for i in range(len(tokens) - n + 1) if tokens[i:i + n] == pt]
    if not hits:
        low, ptl = [t.lower() for t in tokens], [t.lower() for t in pt]
        hits = [(i, i + n) for i in range(len(tokens) - n + 1) if low[i:i + n] == ptl]
    return hits


def parse_cls(res, task):
    v = res.get(task)
    if isinstance(v, dict) and "label" in v:
        return v["label"], v.get("confidence")
    if isinstance(v, (tuple, list)) and len(v) == 2 and isinstance(v[0], str):
        return v[0], v[1]
    if isinstance(v, str):
        return v, None
    raise ValueError(f"unrecognised output for {task!r}: {v!r}")


def parse_multi(res, task):
    v = res.get(task)
    v = [v] if isinstance(v, dict) and "label" in v else v
    probs = {}
    for it in v:
        lab, conf = (it.get("label"), it.get("confidence")) if isinstance(it, dict) else (it if isinstance(it, (tuple, list)) else (it, None))
        probs[lab] = 1.0 if conf is None else float(conf)
    for l in TASKS[task]:
        probs.setdefault(l, 0.0)
    return probs


def combine(pe, pa):
    e, a = max(((e, a) for e, attrs in ALLOWED.items() for a in attrs), key=lambda ea: pe.get(ea[0], 0.0) * pa.get(ea[1], 0.0))
    return f"{e}{SEP}{a}"


def decide_schema(m, tasks):
    sch = m.create_schema()
    for t in tasks:
        if t in ("entity", "attribute"):
            sch = sch.classification(t, list(TASKS[t]), multi_label=True, cls_threshold=0.0)
        else:
            sch = sch.classification(t, list(TASKS[t]), multi_label=False)
    return sch


def decide(m, inputs, tasks):
    if not inputs:
        return []
    with torch.no_grad():
        return m.batch_extract(list(inputs), decide_schema(m, tasks), batch_size=S2_BS, threshold=0.5,
                               max_len=S2_MAX_LEN, include_confidence=True, include_spans=False)


def stage2(m, recs, cand_sets):
    items = []
    for sid, (r, cand) in enumerate(zip(recs, cand_sets)):
        tokens = r["text"].split()
        for (a, o), src in sorted(cand.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
            ao = [None] if a is None else occurrences(tokens, a)
            oo = [None] if o is None else occurrences(tokens, o)
            if not ao or not oo:
                continue
            combos = list(itertools.product(ao, oo))
            if len(combos) > MAX_COMBOS:
                combos = sorted(combos, key=lambda c: abs((c[0] or (0, 0))[0] - (c[1] or (0, 0))[0]))[:MAX_COMBOS]
            items.append({"sid": sid, "aspect": a, "opinion": o, "source": src,
                          "inputs": [mark_input(tokens, ca, co) for ca, co in combos]})
    flat = [x for it in items for x in it["inputs"]]
    p_yes = []
    for res in decide(m, flat, ("linked",)):
        lab, conf = parse_cls(res, "linked")
        conf = 1.0 if conf is None else float(conf)
        p_yes.append(conf if lab == "yes" else 1.0 - conf)
    k = 0
    for it in items:
        ps_ = p_yes[k:k + len(it["inputs"])]; k += len(it["inputs"])
        j = int(np.argmax(ps_))
        it["p_yes"], it["input"] = ps_[j], it["inputs"][j]
    kept = [it for it in items if it["p_yes"] >= (LINKED_CART_TH if it["source"] == "cart" else LINKED_TH)]
    for it, res in zip(kept, decide(m, [it["input"] for it in kept], CLS_TASKS)):
        it["category"] = combine(parse_multi(res, "entity"), parse_multi(res, "attribute")) if HIER else parse_cls(res, "category")[0]
        it["sentiment"] = parse_cls(res, "sentiment")[0]
    quads = [[] for _ in recs]
    for it in kept:
        quads[it["sid"]].append({"aspect": it["aspect"], "opinion": it["opinion"], "category": it["category"], "sentiment": it["sentiment"]})
    return ([{"id": r["id"], "text": r["text"], "quadruples": q} for r, q in zip(recs, quads)],
            len(items), sum(it["source"] == "cart" for it in items), len(kept))


def sync():
    torch.cuda.synchronize()


GPU = gpu_name()
s1_model = AutoExtractor.from_pretrained(str(S1_RUN / "training" / "best"), map_location=device); s1_model.eval()
s1_schema = s1_model.create_schema().entities(S1_ENTS).relations([S1_REL])
s2_model = AutoExtractor.from_pretrained(str(S2_RUN / "training" / "best"), map_location=device); s2_model.eval()
n_params = sum(q.numel() for q in s1_model.parameters()) + sum(q.numel() for q in s2_model.parameters())

stage2(s2_model, gold[:WARMUP_SENTENCES], stage1(s1_model, s1_schema, gold[:WARMUP_SENTENCES]))  # warm-up

torch.cuda.reset_peak_memory_stats()
runs = []
for rep in range(N_REPEATS):
    sync(); t0 = time.perf_counter()
    cand_sets = stage1(s1_model, s1_schema, gold)
    sync(); t1 = time.perf_counter()
    pred, n_cand, n_cart, n_kept = stage2(s2_model, gold, cand_sets)
    sync(); t2 = time.perf_counter()
    runs.append({"stage1_s": t1 - t0, "stage2_s": t2 - t1, "total_s": t2 - t0})
    print(f"Run {rep + 1}/{N_REPEATS}: Stage 1 {t1 - t0:.1f}s | Stage 2 {t2 - t1:.1f}s | total {t2 - t0:.1f}s")

tot = np.array([r["total_s"] for r in runs])
TIMING = {
    "pipeline": "final: GLiNER2.5 -> candidates relation + cartesian -> GLiNER2.5-Decide _s1neg",
    "domain": DOMAIN, "stage2_variant": "hier" if HIER else "flat", "stage2_checkpoint": str(S2_RUN / "training" / "best"),
    "gpu": GPU, "torch": torch.__version__, "date": datetime.datetime.now().isoformat(timespec="seconds"),
    "n_sentences": N, "n_repeats": N_REPEATS, "n_params_stage1_plus_stage2": n_params,
    "stage1_threshold": S1_TH, "linked_threshold": LINKED_TH, "linked_threshold_cart": LINKED_CART_TH,
    "stage1_batch_size": S1_BS, "stage2_batch_size": S2_BS, "stage1_max_len": S1_MAX_LEN, "stage2_max_len": S2_MAX_LEN,
    "stage1_seconds_mean": float(np.mean([r["stage1_s"] for r in runs])),
    "stage2_seconds_mean": float(np.mean([r["stage2_s"] for r in runs])),
    "total_seconds_mean": float(tot.mean()), "total_seconds_std": float(tot.std(ddof=1)), "total_seconds_min": float(tot.min()),
    "ms_per_sentence_mean": float(1000 * tot.mean() / N), "sentences_per_second_mean": float(N / tot.mean()),
    "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
    "candidates": n_cand, "candidates_cartesian": n_cart, "candidates_per_sentence": n_cand / N,
    "pairs_kept_by_linked": n_kept, "quadruples_predicted": sum(len(r["quadruples"]) for r in pred), "runs": runs,
}

_saved_s1 = S1_RUN / "test" / "pair_predictions.jsonl"
if _saved_s1.exists():
    key = lambda r: {(_norm(q.get("aspect"), ASP_NULL), _norm(q.get("opinion"), OPI_NULL)) for q in r["pairs"]}
    TIMING["check_stage1_sentences_different_from_saved"] = sum(
        {k for k, v in c.items() if v == "rel"} != key(s) for c, s in zip(cand_sets, read_jsonl(_saved_s1)))
_spec = importlib.util.spec_from_file_location("acos_report", ACOS_REPORT_PATH)
acos_report = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(acos_report)
TIMING["check_ACOS_f1_this_run"] = acos_report.full_report(gold, pred, with_cardinality=False)["ACOS"]["f1"]
TIMING["check_ACOS_f1_reported"] = _rep["reports"]["cascade"]["ACOS"]["f1"]

out_path = OUT_DIR / f"timing_end_to_end_final_cart_s1neg_{gpu_tag()}_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(TIMING, f, indent=2)

print(f"\n{DOMAIN} | {GPU} | {N} test sentences")
print(f"Total (mean of {N_REPEATS}): {TIMING['total_seconds_mean']:.1f}s ± {TIMING['total_seconds_std']:.1f} | "
      f"Stage 1 {TIMING['stage1_seconds_mean']:.1f}s + Stage 2 {TIMING['stage2_seconds_mean']:.1f}s")
print(f"Per sentence: {TIMING['ms_per_sentence_mean']:.1f} ms | peak memory {TIMING['peak_gpu_memory_gb']:.2f} GB")
for k in ("check_stage1_sentences_different_from_saved", "check_ACOS_f1_this_run", "check_ACOS_f1_reported"):
    if k in TIMING:
        print(f"{k}: {TIMING[k]}")
if abs(TIMING["check_ACOS_f1_this_run"] - TIMING["check_ACOS_f1_reported"]) > 1e-6:
    print("!!! WARNING: ACOS F1 of this run differs from the final report.")
print("Saved:", out_path)

"""
Inference time of the JOINT models (GLiNER2 and GLiNER2.5) on the ACOS test set.
Cluster version of inference_time_gliner2_joint.ipynb / inference_time_gliner25_joint.ipynb:
same schema, same decoding, same protocol; only paths and output name change.

    python time_joint.py --model gliner2  --domain restaurant --version v2
    python time_joint.py --model gliner25 --domain laptop     --version v1

Protocol: model and schema loaded before timing; warm-up on 16 sentences (not timed);
torch.cuda.synchronize() before every clock reading; 3 passes over the whole test set;
timed part = batch_extract + decoding into quadruples; fp32.
Output: <BASE>/inference_timing/<model>_joint_<version>_<domain>_<GPU>.json
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import importlib.util
import json
import platform
import statistics
import time

import torch

from common_timing import BASE, gpu_name, gpu_tag, require

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["gliner2", "gliner25"], required=True)
p.add_argument("--domain", choices=["restaurant", "laptop"], required=True)
p.add_argument("--version", choices=["v1", "v2"], required=True)
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--warmup", type=int, default=16)
p.add_argument("--reps", type=int, default=3)
args = p.parse_args()
DOMAIN, VERSION = args.domain, args.version
EVALUATOR_PATH = BASE / "common" / "evaluator.py"


def choice_value(v):
    return v.get("value") if isinstance(v, dict) else v


# =====================================================================================
# GLiNER2 (span model)
# =====================================================================================
if args.model == "gliner2":
    from gliner2 import GLiNER2

    DATA_DIR = BASE / "gliner2" / "data" / DOMAIN
    CKPT_DIR = {
        ("v1", "restaurant"): BASE / "gliner2" / "results_finetuning" / "restaurant" / "best_model",
        ("v1", "laptop"): BASE / "gliner2" / "results_finetuning" / "laptop_epochs10" / "best_model",
        ("v2", "restaurant"): BASE / "gliner2" / "results_finetuning_v2" / "restaurant" / "best_model",
        ("v2", "laptop"): BASE / "gliner2" / "results_finetuning_v2" / "laptop" / "best_model",
    }[(VERSION, DOMAIN)]
    THRESHOLD = 0.50
    EXPECTED_F1 = {("v1", "restaurant"): 46.89, ("v2", "restaurant"): 48.65,
                   ("v1", "laptop"): 35.82, ("v2", "laptop"): 35.29}
    require(DATA_DIR / "test.jsonl", DATA_DIR / "schema_metadata.json", EVALUATOR_PATH, CKPT_DIR)

    meta = json.loads((DATA_DIR / "schema_metadata.json").read_text(encoding="utf-8"))
    CATEGORY_CHOICES = meta["category_choices"]
    SENTIMENT_CHOICES = ["negative", "neutral", "positive"]

    def humanize(label):
        return label.replace("_", " ").strip().lower()

    ENTITY_TO_ATTRS = {}
    for cat in CATEGORY_CHOICES:
        e, a = cat.split("#", 1)
        ENTITY_TO_ATTRS.setdefault(e, set()).add(a)
    ENTITY_RAW = sorted(ENTITY_TO_ATTRS)
    ATTR_RAW = sorted({a for s in ENTITY_TO_ATTRS.values() for a in s})
    H2R_ENT = {humanize(e): e for e in ENTITY_RAW}
    H2R_ATT = {humanize(a): a for a in ATTR_RAW}
    VALID_PAIRS = set(CATEGORY_CHOICES)

    gold = []
    with open(DATA_DIR / "test.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(l for l in f if l.strip()):
            rec = json.loads(line)
            quads = []
            for s in rec["output"]["json_structures"]:
                (_, fields), = s.items()
                quads.append({"aspect": fields.get("aspect") or None,
                              "category": choice_value(fields.get("category")),
                              "opinion": fields.get("opinion") or None,
                              "sentiment": choice_value(fields.get("sentiment"))})
            gold.append({"id": i, "text": rec["input"], "quadruples": quads})

    model = GLiNER2.from_pretrained(str(CKPT_DIR))
    model.to("cuda")
    model.eval()

    schema = (
        model.create_schema()
        .structure("acos_record")
            .field("aspect", dtype="str", description=(
                "Exact aspect expression copied verbatim from the input text. "
                "Do not paraphrase or invent text. "
                "If the aspect is implicit and no explicit aspect expression "
                "is present, leave this field empty."))
            .field("opinion", dtype="str", description=(
                "Exact opinion expression copied verbatim from the input text. "
                "Do not paraphrase or invent text. "
                "If the opinion is implicit and no explicit opinion expression "
                "is present, leave this field empty."))
            .field("category_entity", dtype="str", choices=[humanize(e) for e in ENTITY_RAW], description=(
                "Choose the ACOS taxonomy entity or target component for "
                "this specific aspect-opinion record."))
            .field("category_attribute", dtype="str", choices=[humanize(a) for a in ATTR_RAW], description=(
                "Choose the ACOS taxonomy attribute or property evaluated "
                "in this specific aspect-opinion record."))
            .field("sentiment", dtype="str", choices=SENTIMENT_CHOICES, description=(
                "Choose the sentiment polarity associated specifically "
                "with this aspect-opinion record."))
    )
    EXTRACT_KWARGS = dict(threshold=THRESHOLD, max_len=None, overlap_policy="allow",
                          format_results=True, include_confidence=False, include_spans=False)

    def _unwrap(v):
        if v is None or isinstance(v, str):
            return v
        if isinstance(v, dict):
            for k in ("text", "value", "label", "choice", "name"):
                if k in v:
                    return v[k]
            return None
        if isinstance(v, (list, tuple)):
            return _unwrap(v[0]) if v else None
        return str(v)

    def _text(v):
        v = _unwrap(v)
        if isinstance(v, str):
            v = v.strip()
        return v or None

    def _choice(v):
        v = _unwrap(v)
        return None if v is None else str(v).strip().lower()

    def decode(raw, texts):
        out = []
        for sid, (text, res) in enumerate(zip(texts, raw)):
            structs = res.get("acos_record", []) if isinstance(res, dict) else []
            if isinstance(structs, dict):
                structs = [structs]
            quads = []
            for item in structs or []:
                if not isinstance(item, dict):
                    continue
                ent = H2R_ENT.get(_choice(item.get("category_entity")))
                att = H2R_ATT.get(_choice(item.get("category_attribute")))
                sent = _choice(item.get("sentiment"))
                if ent is None or att is None or sent not in SENTIMENT_CHOICES:
                    continue
                cat = f"{ent}#{att}"
                if cat not in VALID_PAIRS:
                    continue
                quads.append({"aspect": _text(item.get("aspect")), "category": cat,
                              "opinion": _text(item.get("opinion")), "sentiment": sent})
            out.append({"id": sid, "text": text, "quadruples": quads})
        return out

# =====================================================================================
# GLiNER2.5 (boundary model)
# =====================================================================================
else:
    from gliner2 import AutoExtractor

    G25 = BASE / "gliner25"
    DATA_DIR = {"restaurant": G25 / "data" / "restaurant",
                "laptop": G25 / "data_shared_prefix" / "laptop"}[DOMAIN]
    CKPT_DIR = {
        ("v1", "restaurant"): G25 / "results_finetuning" / "restaurant" / "seed_42" / "training" / "best",
        ("v1", "laptop"): G25 / "results_finetuning" / "laptop_shared_prefix" / "seed_42_20260918_141412" / "training" / "best",
        ("v2", "restaurant"): G25 / "results_finetuning_v2" / "restaurant" / "seed_42" / "training" / "best",
        ("v2", "laptop"): G25 / "results_finetuning_v2" / "laptop_shared_prefix" / "seed_42_20260924_141604" / "training" / "best",
    }[(VERSION, DOMAIN)]
    THRESHOLD = {("v1", "restaurant"): 0.08, ("v1", "laptop"): 0.20,
                 ("v2", "restaurant"): 0.05, ("v2", "laptop"): 0.10}[(VERSION, DOMAIN)]
    EXPECTED_F1 = {("v1", "restaurant"): 43.60, ("v2", "restaurant"): 41.96,
                   ("v1", "laptop"): 31.51, ("v2", "laptop"): 31.97}
    require(DATA_DIR / "test.jsonl", DATA_DIR / "schema_metadata.json", EVALUATOR_PATH, CKPT_DIR)

    meta = json.loads((DATA_DIR / "schema_metadata.json").read_text(encoding="utf-8"))
    CATEGORY_CHOICES = list(meta["category_choices"])
    SENTIMENT_CHOICES = list(meta["sentiment_choices"])

    gold = []
    with open(DATA_DIR / "test.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(l for l in f if l.strip()):
            row = json.loads(line)
            quads = []
            for item in row["output"]["json_structures"]:
                a = item["acos"]
                quads.append({"aspect": a["aspect"] or None, "opinion": a["opinion"] or None,
                              "category": choice_value(a["category"]),
                              "sentiment": choice_value(a["sentiment"])})
            gold.append({"id": i, "text": row["input"], "quadruples": quads})

    model = AutoExtractor.from_pretrained(str(CKPT_DIR), map_location=torch.device("cuda"))
    model.eval()
    assert type(model).__name__ == "BoundaryExtractor"

    CATEGORY_DESCRIPTION = {"restaurant": "ACOS aspect category from the fixed domain ontology.",
                            "laptop": "ACOS aspect category from the fixed Laptop ontology."}[DOMAIN]
    schema = (
        model.create_schema()
        .structure("acos", mode="anchorless")
            .field("aspect", dtype="str", cardinality="optional_one", description=(
                "Explicit aspect term evaluated in the review, copied "
                "verbatim from the text. Absent when implicit."))
            .field("opinion", dtype="str", cardinality="optional_one", description=(
                "Explicit opinion expression associated with the aspect, "
                "copied verbatim from the text. Absent when implicit."))
            .field("category", dtype="str", choices=CATEGORY_CHOICES, cardinality="required_one",
                   description=CATEGORY_DESCRIPTION)
            .field("sentiment", dtype="str", choices=SENTIMENT_CHOICES, cardinality="required_one",
                   description="Sentiment polarity of this ACOS record.")
    )
    EXTRACT_KWARGS = dict(threshold=THRESHOLD, overlap_policy=model._resolved_overlap_policy(None),
                          include_confidence=False, include_spans=False)

    def _field(v):
        if v is None:
            return None
        if isinstance(v, str):
            return v or None
        if isinstance(v, dict):
            for k in ("value", "label", "text"):
                if k in v:
                    return v[k] if v[k] not in (None, "") else None
        return None

    def decode(raw, texts):
        out = []
        for sid, (text, res) in enumerate(zip(texts, raw)):
            records = res.get("acos", []) if isinstance(res, dict) else []
            quads = []
            for r in records:
                q = {"aspect": _field(r.get("aspect")), "opinion": _field(r.get("opinion")),
                     "category": _field(r.get("category")), "sentiment": _field(r.get("sentiment"))}
                if q["category"] in CATEGORY_CHOICES and q["sentiment"] in SENTIMENT_CHOICES:
                    quads.append(q)
            out.append({"id": sid, "text": text, "quadruples": quads})
        return out

# =====================================================================================
# Timing (identical for both models)
# =====================================================================================
texts = [r["text"] for r in gold]
GPU = gpu_name()
print(f"{args.model} {VERSION} {DOMAIN} | {GPU} | {len(texts)} sentences | checkpoint {CKPT_DIR}")


def run_once(batch_texts, bs):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    raw = model.batch_extract(batch_texts, schema, batch_size=bs, **EXTRACT_KWARGS)
    pred = decode(raw, batch_texts)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, pred


bs = args.batch_size
while True:                                   # warm-up (not timed); halve the batch on OOM
    try:
        run_once(texts[:args.warmup], bs)
        run_once(texts[:bs * 2], bs)
        break
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if bs == 1:
            raise
        bs //= 2
        print("Out of memory -> batch_size", bs)

torch.cuda.reset_peak_memory_stats()
times, preds = [], []
for rep in range(args.reps):
    t, pred = run_once(texts, bs)
    times.append(t)
    preds.append(pred)
    print(f"Run {rep + 1}: {t:.2f} s ({1000 * t / len(texts):.1f} ms/sentence)")

spec = importlib.util.spec_from_file_location("acos_evaluator", EVALUATOR_PATH)
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
f1 = float(evaluator.evaluate_acos(gold, preds[0])["primary"]["f1"])
f1 = f1 * 100 if f1 <= 1 else f1
expected = EXPECTED_F1[(VERSION, DOMAIN)]

mean_s = statistics.mean(times)
result = {
    "model": f"{args.model}_joint", "version": VERSION, "domain": DOMAIN,
    "checkpoint": str(CKPT_DIR), "threshold": THRESHOLD,
    "gpu": GPU, "torch": torch.__version__, "python": platform.python_version(),
    "dtype": str(next(model.parameters()).dtype),
    "n_params": sum(q.numel() for q in model.parameters()),
    "n_sentences": len(texts), "batch_size": bs, "warmup_sentences": args.warmup, "n_reps": args.reps,
    "times_s": times, "total_mean_s": mean_s,
    "total_std_s": statistics.stdev(times) if len(times) > 1 else 0.0,
    "ms_per_sentence": 1000 * mean_s / len(texts),
    "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
    "same_output_across_reps": all(x == preds[0] for x in preds),
    "test_acos_f1": f1, "expected_test_acos_f1": expected,
}
out_dir = BASE / "inference_timing"
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / f"{args.model}_joint_{VERSION}_{DOMAIN}_{gpu_tag()}.json"
out.write_text(json.dumps(result, indent=2))
print(json.dumps({k: result[k] for k in ("ms_per_sentence", "total_std_s", "batch_size", "test_acos_f1", "expected_test_acos_f1")}, indent=2))
if abs(f1 - expected) > 0.05:
    print("!!! WARNING: F1 differs from the thesis -> wrong checkpoint/threshold or different library versions")
print("Saved:", out)

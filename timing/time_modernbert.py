"""
Inference time of the ModernBERT pipeline (Step 1 + Step 2) on the ACOS test set.
Cluster version of timing_modernbert_end_to_end.ipynb: identical logic, only paths/args change.

    python time_modernbert.py --domain restaurant
    python time_modernbert.py --domain laptop

Two modes, as in the notebook: per_sentence (batch 1/1, as originally evaluated) and
batched (16 sentences / 32 pairs, same batch granularity as GLiNER2.5).
Output: <BASE>/baseline_moderbert_seed42/results/timing_end_to_end_modernbert_<mode>_<GPU>_<domain>.json
"""
import argparse
import datetime
import json
import os
import pickle
import statistics
import sys
import time

import torch
import transformers
from transformers import AutoTokenizer

from common_timing import BASE, gpu_name, gpu_tag

p = argparse.ArgumentParser()
p.add_argument("--domain", choices=["restaurant", "laptop"], required=True)
p.add_argument("--reps", type=int, default=3)
p.add_argument("--warmup", type=int, default=16)
args = p.parse_args()

MB = BASE / "baseline_moderbert_seed42"
ROOTS = [MB, MB / "data", MB / "results", MB / "results" / "results_step2", BASE]


def find(*rels):
    for root in ROOTS:
        for rel in rels:
            q = root / rel
            if q.exists():
                return str(q)
    raise FileNotFoundError(f"Not found: {rels} in {[str(r) for r in ROOTS]}")


SRC_DIR = os.path.dirname(find("src/acos_model.py"))
sys.path.insert(0, SRC_DIR)
from acos_model import ModernBertACOS_Extractor, ModernBertACOSClassifier  # noqa: E402
from acos_utils import get_spans, token_preds_to_word_tags  # noqa: E402

device = torch.device("cuda")
GPU = gpu_name()
print("GPU:", GPU, "| torch", torch.__version__, "| transformers", transformers.__version__, "| src:", SRC_DIR)

if args.domain == "restaurant":
    cfg = {"step1": find("models/best_multitask_extractor_restaurant/pytorch_model.bin"),
           "backbone": find("models/best_model_restaurant"),
           "classifier": find("models/best_classifier_restaurant/pytorch_model.bin"),
           "categories": find("data/data_coppie/restaurant_categories.pkl"),
           "step2_json": find("results/results_step2/risultati_step2_rest/test_step2_restaurant.json"),
           "e2e_pt": find("pred_e2e_restaurant.pt", "results/pred_e2e_restaurant.pt"),
           "e2e_json": find("e2e_restaurant.json", "results/e2e_restaurant.json"),
           "n_sentences": 583}
else:
    cfg = {"step1": find("models/best_multitask_extractor_laptop/pytorch_model.bin"),
           "backbone": find("models/best_model_laptop"),
           "classifier": find("models/best_classifier_laptop/pytorch_model.bin"),
           "categories": find("data/data_coppie/laptop_categories.pkl"),
           "step2_json": find("results/results_step2/risultati_step2_laptop/test_step2_laptop.json",
                              "risultati_step2_laptop/test_step2_laptop.json"),
           "e2e_pt": find("pred_e2e_laptop.pt", "results/pred_e2e_laptop.pt"),
           "e2e_json": find("e2e_laptop.json", "results/e2e_laptop.json"),
           "n_sentences": 816}

MODES = {"per_sentence": {"step1_bs": 1, "step2_bs": 1}, "batched": {"step1_bs": 16, "step2_bs": 32}}
MAX_LEN = 128
ID2LABEL = {0: 'O', 1: 'B-ASP', 2: 'I-ASP', 3: 'B-OPI', 4: 'I-OPI'}
OUT_DIR = os.path.dirname(cfg["e2e_json"])

tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")


def sync():
    torch.cuda.synchronize()


def run_step1(model_1, texts, bs):
    out = []
    for i in range(0, len(texts), bs):
        words = [t.split() for t in texts[i:i + bs]]
        enc = tokenizer(words, is_split_into_words=True, return_tensors="pt", truncation=True,
                        max_length=MAX_LEN, padding="max_length").to(device)
        with torch.no_grad(), torch.amp.autocast(device_type=device.type):
            o = model_1(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        token_preds = o["token_logits"].cpu().numpy()
        imp_a = torch.argmax(o["imp_asp_logits"], dim=-1).tolist()
        imp_o = torch.argmax(o["imp_opi_logits"], dim=-1).tolist()
        for j, w in enumerate(words):
            tags = token_preds_to_word_tags(token_preds[j], enc.word_ids(j), len(w), ID2LABEL)
            A, O = get_spans(tags, "B-ASP", "I-ASP"), get_spans(tags, "B-OPI", "I-OPI")
            if imp_a[j] == 1 or len(A) == 0: A.append((-1, -1))
            if imp_o[j] == 1 or len(O) == 0: O.append((-1, -1))
            out.append((list(set(A)), list(set(O))))
    return out


def run_step2(model_2, texts, spans, bs, cats, threshold):
    items = []
    for k, (t, (A, O)) in enumerate(zip(texts, spans)):
        w = t.split()
        for a in A:
            for o in O:
                a_s = " ".join(w[a[0]:a[1]]) if a != (-1, -1) else "null"
                o_s = " ".join(w[o[0]:o[1]]) if o != (-1, -1) else "null"
                items.append((k, t, a_s, o_s))
    preds = [set() for _ in texts]
    for i in range(0, len(items), bs):
        b = items[i:i + bs]
        enc = tokenizer([x[1] for x in b], [f"aspect: {x[2]} opinion: {x[3]}" for x in b], return_tensors="pt",
                        truncation=True, max_length=MAX_LEN, padding="max_length").to(device)
        with torch.no_grad(), torch.amp.autocast(device_type=device.type):
            out2 = model_2(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        logits = out2["logits"] if isinstance(out2, dict) else out2
        probs = torch.softmax(logits, dim=-1).cpu()
        for (k, _, a_s, o_s), pr in zip(b, probs):
            for c, dist in enumerate(pr):
                if dist[3].item() > threshold:
                    continue
                preds[k].add((a_s, cats[c], o_s, int(torch.argmax(dist[:3]).item())))
    return preds, len(items)


def acos_f1(pred, gold):
    tp = sum(len(a & b) for a, b in zip(pred, gold)); n_p = sum(map(len, pred)); n_g = sum(map(len, gold))
    P = tp / n_p if n_p else 0.0; R = tp / n_g if n_g else 0.0
    return 2 * P * R / (P + R) if P + R else 0.0


dom = args.domain
cats = pickle.load(open(cfg["categories"], "rb"))
threshold = float(json.load(open(cfg["step2_json"]))["best_threshold"])
d = torch.load(cfg["e2e_pt"], weights_only=False)
texts, gold, saved = list(d["testi"]), [set(x) for x in d["true_str"]], [set(x) for x in d["pred_str"]]
assert len(texts) == cfg["n_sentences"]
f1_reported = json.load(open(cfg["e2e_json"]))["exact_match_string"]["f1"]

model_1 = ModernBertACOS_Extractor(num_labels=5).to(device)
model_1.load_state_dict(torch.load(cfg["step1"], map_location=device, weights_only=True)); model_1.eval()
model_2 = ModernBertACOSClassifier(cfg["backbone"], len(cats)).to(device)
missing, _ = model_2.load_state_dict(torch.load(cfg["classifier"], map_location=device, weights_only=True), strict=False)
assert not [k for k in missing if "heads" in k], "Step 2 heads not loaded!"
model_2.eval()
n_params = sum(q.numel() for q in model_1.parameters()) + sum(q.numel() for q in model_2.parameters())

for mode, bs in MODES.items():
    w_sp = run_step1(model_1, texts[:args.warmup], bs["step1_bs"])                        # warm-up
    run_step2(model_2, texts[:args.warmup], w_sp, bs["step2_bs"], cats, threshold)
    sync()
    torch.cuda.reset_peak_memory_stats()
    runs = []
    for r in range(args.reps):
        sync(); t0 = time.perf_counter()
        spans = run_step1(model_1, texts, bs["step1_bs"])
        sync(); t1 = time.perf_counter()
        preds, n_pairs = run_step2(model_2, texts, spans, bs["step2_bs"], cats, threshold)
        sync(); t2 = time.perf_counter()
        runs.append({"stage1_s": t1 - t0, "stage2_s": t2 - t1, "total_s": t2 - t0})

    f1 = acos_f1(preds, gold)
    n_diff = sum(a != b for a, b in zip(preds, saved))
    tot = [x["total_s"] for x in runs]
    res = {
        "pipeline": "ModernBERT: Step 1 (BIO+CRF, implicit from [CLS]) -> cartesian product -> Step 2 (cross-encoder, 'invalid' threshold)",
        "domain": dom, "mode": mode, "gpu": GPU, "torch": torch.__version__, "transformers": transformers.__version__,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_sentences": len(texts), "n_repeats": args.reps, "n_warmup_sentences": args.warmup,
        "n_params_step1_plus_step2": n_params,
        "model_loading_included": False, "precision": "AMP (autocast fp16)",
        "invalid_threshold": threshold, "stage1_batch_size": bs["step1_bs"], "stage2_batch_size": bs["step2_bs"],
        "stage1_max_len": MAX_LEN, "stage2_max_len": MAX_LEN,
        "stage1_seconds_mean": statistics.mean(x["stage1_s"] for x in runs),
        "stage2_seconds_mean": statistics.mean(x["stage2_s"] for x in runs),
        "total_seconds_mean": statistics.mean(tot),
        "total_seconds_std": statistics.stdev(tot) if len(tot) > 1 else 0.0,
        "total_seconds_min": min(tot),
        "ms_per_sentence_mean": statistics.mean(tot) / len(texts) * 1000,
        "sentences_per_second_mean": len(texts) / statistics.mean(tot),
        "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "candidates": n_pairs, "candidates_per_sentence": n_pairs / len(texts),
        "quadruples_predicted": sum(map(len, preds)), "runs": runs,
        "check_sentences_different_from_saved_predictions": n_diff,
        "check_ACOS_f1_this_run": f1, "check_ACOS_f1_reported": f1_reported,
    }
    out = f"{OUT_DIR}/timing_end_to_end_modernbert_{mode}_{gpu_tag()}_{dom}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"{dom:10s} {mode:12s} | Step 1 {res['stage1_seconds_mean']:.1f}s | Step 2 {res['stage2_seconds_mean']:.1f}s | "
          f"total {res['total_seconds_mean']:.1f}s (+- {res['total_seconds_std']:.1f}) | {res['ms_per_sentence_mean']:.0f} ms/sentence | "
          f"pairs {n_pairs} | sentences different from saved {n_diff} | F1 {f1:.4f} (reported {f1_reported:.4f})")
    if n_diff > 0.01 * len(texts):
        print(f"!!! WARNING {dom}/{mode}: {n_diff} sentences differ from the saved predictions (>1%): check models/versions")
    print("Saved:", out)

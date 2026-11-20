"""Lists which files needed by the timing scripts are present/missing in the project folder."""
from common_timing import BASE

G2, G25, P = BASE / "gliner2", BASE / "gliner25", BASE / "pipeline_gliner25"
MB = BASE / "baseline_moderbert_seed42"
NEEDED = {
    "common": [BASE / "common/evaluator.py", BASE / "common/acos_report.py"],
    "GLiNER2 joint": [
        G2 / "data/restaurant/test.jsonl", G2 / "data/restaurant/schema_metadata.json",
        G2 / "data/laptop/test.jsonl", G2 / "data/laptop/schema_metadata.json",
        G2 / "results_finetuning/restaurant/best_model", G2 / "results_finetuning/laptop_epochs10/best_model",
        G2 / "results_finetuning_v2/restaurant/best_model", G2 / "results_finetuning_v2/laptop/best_model"],
    "GLiNER2.5 joint": [
        G25 / "data/restaurant/test.jsonl", G25 / "data/restaurant/schema_metadata.json",
        G25 / "data_shared_prefix/laptop/test.jsonl", G25 / "data_shared_prefix/laptop/schema_metadata.json",
        G25 / "results_finetuning/restaurant/seed_42/training/best",
        G25 / "results_finetuning/laptop_shared_prefix/seed_42_20260918_141412/training/best",
        G25 / "results_finetuning_v2/restaurant/seed_42/training/best",
        G25 / "results_finetuning_v2/laptop_shared_prefix/seed_42_20260924_141604/training/best"],
    "GLiNER2.5 pipeline": [x for d, h in (("restaurant", ""), ("laptop", "_hier")) for x in (
        P / f"data/{d}/step1/gold_test_canonical.jsonl", P / f"data/{d}/step1/schema_metadata.json",
        P / f"data/{d}/step2_decide{h}/schema_step2.json",
        P / f"results_step1/{d}/seed_42/training/best", P / f"results_step1/{d}/seed_42/dev/selection.json",
        P / f"results_step1/{d}/seed_42/test/pair_predictions.jsonl",
        P / f"results_step2/{d}/seed_42{h}_splittasks_s1neg/training/best",
        P / f"results_pipeline_full/{d}/seed_42{h}_cart_s1neg/test/reports.json")],
    "ModernBERT pipeline": [BASE / "src/acos_model.py", BASE / "src/acos_utils.py"] + [x for d, s in (("restaurant", "rest"), ("laptop", "laptop")) for x in (
        MB / f"models/best_multitask_extractor_{d}/pytorch_model.bin", MB / f"models/best_model_{d}",
        MB / f"models/best_classifier_{d}/pytorch_model.bin", MB / f"data/data_coppie/{d}_categories.pkl",
        MB / f"results/results_step2/risultati_step2_{s}/test_step2_{d}.json",
        MB / f"results/pred_e2e_{d}.pt", MB / f"results/e2e_{d}.json")],
}
n_missing = 0
for group, paths in NEEDED.items():
    print(f"\n== {group}")
    for p in paths:
        ok = p.exists()
        n_missing += not ok
        print(("  OK       " if ok else "  MISSING  ") + str(p.relative_to(BASE)))
print(f"\n{n_missing} missing" if n_missing else "\nAll files present.")

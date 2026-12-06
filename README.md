# Aspect-Category-Opinion-Sentiment (ACOS) Quadruple Extraction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers%20%7C%20GLiNER-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end NLP framework for **Aspect-Category-Opinion-Sentiment (ACOS) Quadruple Extraction** on the **Restaurant-ACOS** and **Laptop-ACOS** benchmarks (Cai et al., ACL 2021). 

This repository contains the official implementation, training pipelines, and evaluation notebooks developed for my Master's Thesis. The project explores and compares two distinct paradigms to tackle both explicit and **implicit** aspect/opinion extraction (`NULL` spans):
1. **ModernBERT Joint Baseline:** A multi-task span/token-level architecture with biaffine/MLP pairing.
2. **TACOS (Two-stage Aspect-Category-Opinion-Sentiment):** A decomposed cascade architecture leveraging **GLiNER2.5** for span extraction & candidate linking, paired with **GLiNER2.5-Decide** for hierarchical category classification and sentiment polarity detection.

---

## Key Highlights & Engineering Contributions

* **Handling Implicit Mentions (`NULL` Spans):** Designed dual-threshold candidate generation (`linked` + Cartesian product augmentation) to recover implicit aspect/opinion pairs typically missed by standard span extractors.
* **Hierarchical Category Decomposition:** Addressed the long-tail distribution of Laptop-ACOS (**121 fine-grained categories**) by decomposing category prediction into `Entity` + `Attribute` classification, achieving **91.7% Entity accuracy** on correctly paired spans.
* **Leakage-Free Evaluation Protocol:** Built an evaluation suite strictly aligned with Cai et al. (exact string-level quadruple matching), performing all threshold tuning exclusively on the `DEV` split before single-pass evaluation on `TEST`.
* **Error Cascade Diagnostics:** Implemented granular breakdown analysis across quadruple types (`EA&EO`, `IA&EO`, `EA&IO`, `IA&IO`), category frequency buckets, and gold-pair upper-bound profiling.

---

## Experimental Results (Test Set)

All models are evaluated using exact quadruple micro-F1 (`(Aspect, Category, Opinion, Sentiment)`) following the official ACOS evaluation protocol.

### Overall Comparison

| Domain | Model / Architecture | Precision | Recall | **F1-Score** | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Restaurant-ACOS** | Extract-Classify-ACOS *(Cai et al., 2021)* | 0.3854 | 0.5296 | 0.4461 | Literature baseline |
| **Restaurant-ACOS** | ModernBERT *(Ours)* | 0.5159 | 0.4432 | 0.4768 | **+3.07 F1** over baseline; 0.5512 F1 on Explicit (`EA&EO`) |
| **Restaurant-ACOS** | TACOS — GLiNER2.5 + Decide *(Ours)* | **0.6799** | 0.5055 | 0.5798 | **+13.37 F1** vs literature; **+10.30 F1** vs ModernBERT |
| **Restaurant-ACOS** | **TACOS + Cartesian Augmentation (`_cart`)** | 0.5761 | **0.5993** | **0.5875** | **+11.07 F1** vs ModernBERT; boosts `EA&IO` F1 from 0.1944 to **0.2984** (`0.7769` gold-pair upper bound) |
| **Laptop-ACOS** | Extract-Classify-ACOS *(Cai et al., 2021)* | — | — | 0.3580 | Literature baseline |
| **Laptop-ACOS** | ModernBERT Baseline *(Ours)* | — | — | 0.3766 | Single-stage baseline |
| **Laptop-ACOS** | **TACOS — GLiNER2.5 + Decide (Ours)** | 0.4328 | **0.4466** | **0.4396** | **+8.16 F1** vs literature; **+6.30 F1** vs ModernBERT |
| **Laptop-ACOS** | **TACOS + Cartesian Augmentation (`_cart`)** | 0.4090 | **0.4622** | 0.4340 | Boosts Implicit Opinion (`EA&IO`) F1 from 0.2815 to **0.3073** |

### Quadruple Type Breakdown (Explicit vs. Implicit)

| Model (Domain) | `EA & EO` (Explicit) | `IA & EO` (Implicit Aspect) | `EA & IO` (Implicit Opinion) | `IA & IO` (Both Implicit) |
| :--- | :---: | :---: | :---: | :---: |
| **ModernBERT** *(Restaurant)* | 0.5512 | 0.3756 | 0.0620 | 0.2368 |
| **TACOS `_cart`** *(Restaurant)* | **0.6745** | **0.5211** | **0.2984** | **0.4970** |
| **TACOS `_cart`** *(Laptop)* | **0.5060** | **0.3694** | **0.3073** | **0.2564** |

> **Key Takeaway:** Across both domains, the two-stage **TACOS** architecture substantially outperforms single-stage encoder baselines (ModernBERT), achieving **58.75 F1** on Restaurant-ACOS (+11.07 F1) and **43.96 F1** on Laptop-ACOS (+6.30 F1). Adding dual-threshold Cartesian candidate augmentation (`_cart`: $\tau_{\text{rel}}=0.5$, $\tau_{\text{cart}}=0.6$) yields further gains on Restaurant-ACOS by markedly improving recall and implicit opinion recovery (`EA&IO` F1 jumping from `0.1944` to `0.2984`).

---

## Repository Structure

```text
├── pipeline_gliner25/                              # Main TACOS two-stage framework (GLiNER2.5 -> GLiNER2.5-Decide)
│   ├── notebooks/
│   │   ├── 01_preprocessing_stage1.ipynb               # Stage 1 dataset formatting & canonicalization
│   │   ├── 02_stage1_training_restaurant_gliner25.ipynb # Stage 1 entity & relation training (Restaurant)
│   │   ├── 03_stage1_training_laptop_gliner25.ipynb    # Stage 1 entity & relation training (Laptop)
│   │   ├── 04*_preprocessing_stage2_*.ipynb            # Stage 2 Decide preprocessing (standard, hierarchical, Stage-1 negatives)
│   │   ├── 05*_stage2_decide_training_*.ipynb          # Stage 2 Decide training notebooks (Restaurant & Laptop)
│   │   ├── pipeline_gliner25_restaurant.ipynb          # End-to-end cascade evaluation (Restaurant)
│   │   ├── pipeline_gliner25_laptop.ipynb              # End-to-end cascade evaluation (Laptop)
│   │   ├── pipeline_gliner25_cart_restaurant_2.ipynb   # End-to-end cascade + Cartesian candidates (_cart, Restaurant)
│   │   ├── pipeline_gliner25_cart_laptop.ipynb         # End-to-end cascade + Cartesian candidates (_cart, Laptop)
│   │   └── pipeline_gliner25_s1sweep_*.ipynb           # Stage 1 threshold sensitivity & bootstrap significance
│   ├── data/                                           # Preprocessed Stage 1 & Stage 2 datasets
│   ├── results_step1/                                  # Stage 1 checkpoints & span/pair predictions
│   ├── results_step2/                                  # Stage 2 Decide checkpoints & validation logs
│   ├── results_pipeline_full/                          # Full end-to-end test reports & breakdowns
│   └── analysis/                                       # Attribute confusion & error analysis artifacts
├── gliner25/                                       # Single-stage / joint GLiNER2.5 zero-shot & fine-tuning experiments
│   ├── notebooks/                                      # Zero-shot, standard fine-tuning & shared-prefix ablations
│   ├── data/                                           # Formatted JSONL datasets & schema metadata
│   └── results_*/                                      # Zero-shot and fine-tuning evaluation outputs
├── gliner2/                                        # GLiNER2 baseline fine-tuning data & checkpoints
├── baseline_moderbert_seed42/                      # ModernBERT joint multi-task baseline
│   ├── config/                                         # Training & inference JSON configs (Step 1 & Step 2)
│   ├── data/                                           # Token-aligned datasets & candidate pair pickles
│   ├── notebooks/                                      # Preprocessing, training & evaluation notebooks
│   └── results/                                        # E2E predictions, grid-search curves & timing logs
├── category_agent/                                 # LLM / GEPA-based category classification & ablation experiments
│   ├── 02_category_agent_candidates.ipynb              # Candidate generation for category disambiguation
│   ├── 03_baselines_category.ipynb                     # Statistical & zero-shot category baselines
│   ├── 04_category_agent.ipynb                         # Agentic category refinement (Gemini / Qwen)
│   └── 05_category_agent_gepa.ipynb                    # Prompt optimization via GEPA
├── src/                                            # Core PyTorch modules for ModernBERT baseline
│   ├── acos_dataset.py                                 # Dataset & dataloader definitions
│   ├── acos_model.py                                   # Joint span/pairing model architecture
│   └── acos_utils.py                                   # Alignment & decoding helpers
├── common/                                         # Shared evaluation suite across all paradigms
│   ├── acos_report.py                                  # Micro/macro metrics, EA/IA/EO/IO & cardinality breakdowns
│   └── evaluator.py                                    # Official string-level ACOS quadruple evaluator
├── data_quad/                                      # Raw Restaurant-ACOS & Laptop-ACOS TSV splits
├── data_parsing/                                   # Parsed intermediate pickle splits
├── training/                                       # Legacy GLiNER2 & ModernBERT training notebooks
├── timing/ & inference_timing/                     # Latency benchmarking scripts & GPU timing logs
├── docker/ & build/                                # Dockerfiles & shell scripts for reproducible execution
└── README.md

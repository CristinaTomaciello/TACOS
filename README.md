# Aspect-Category-Opinion-Sentiment (ACOS) Quadruple Extraction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers%20%7C%20GLiNER-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end NLP framework for **Aspect-Category-Opinion-Sentiment (ACOS) Quadruple Extraction** on the **Restaurant-ACOS** and **Laptop-ACOS** benchmarks (Cai et al., ACL 2021)[cite: 5]. 

This repository contains the official implementation, training pipelines, and evaluation notebooks developed for my Master's Thesis. The project explores and compares two distinct paradigms to tackle both explicit and **implicit** aspect/opinion extraction (`NULL` spans)[cite: 5]:
1. **ModernBERT Joint Baseline:** A multi-task span/token-level architecture with biaffine/MLP pairing[cite: 5].
2. **TACOS (Two-stage Aspect-Category-Opinion-Sentiment):** A decomposed cascade architecture leveraging **GLiNER2.5** for span extraction & candidate linking, paired with **GLiNER2.5-Decide** for hierarchical category classification and sentiment polarity detection[cite: 5].

---

## Key Highlights & Engineering Contributions

* **Handling Implicit Mentions (`NULL` Spans):** Designed dual-threshold candidate generation (`linked` + Cartesian product augmentation) to recover implicit aspect/opinion pairs typically missed by standard span extractors.
* **Hierarchical Category Decomposition:** Addressed the long-tail distribution of Laptop-ACOS (**121 fine-grained categories**) by decomposing category prediction into `Entity` + `Attribute` classification, achieving **91.7% Entity accuracy** on correctly paired spans.
* **Leakage-Free Evaluation Protocol:** Built an evaluation suite strictly aligned with Cai et al. (exact string-level quadruple matching), performing all threshold tuning exclusively on the `DEV` split before single-pass evaluation on `TEST`.
* **Error Cascade Diagnostics:** Implemented granular breakdown analysis across quadruple types (`EA&EO`, `IA&EO`, `EA&IO`, `IA&IO`), category frequency buckets, and gold-pair upper-bound profiling[cite: 4, 5].

---

## Experimental Results (Test Set)

All models are evaluated using exact quadruple micro-F1 (`(Aspect, Category, Opinion, Sentiment)`) following the official ACOS evaluation protocol[cite: 4, 5].

### Overall Comparison

| Domain | Model / Architecture | Precision | Recall | **F1-Score** | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Restaurant-ACOS** | Extract-Classify-ACOS *(Cai et al., 2021)* | 0.3854 | 0.5296 | 0.4461 | Literature baseline[cite: 5] |
| **Restaurant-ACOS** | ModernBERT *(Ours)* | 0.5159 | 0.4432 | 0.4768 | **+3.07 F1** over baseline; 0.5512 F1 on Explicit (`EA&EO`)[cite: 4, 5] |
| **Restaurant-ACOS** | TACOS — GLiNER2.5 + Decide *(Ours)* | **0.6799** | 0.5055 | 0.5798 | **+13.37 F1** vs literature; **+10.30 F1** vs ModernBERT[cite: 4] |
| **Restaurant-ACOS** | **TACOS + Cartesian Augmentation (`_cart`)** | 0.5761 | **0.5993** | **0.5875** | **+11.07 F1** vs ModernBERT; boosts `EA&IO` F1 from 0.1944 to **0.2984** (`0.7769` gold-pair upper bound)[cite: 4] |
| **Laptop-ACOS** | Extract-Classify-ACOS *(Cai et al., 2021)* | — | — | 0.3580 | Literature baseline[cite: 5] |
| **Laptop-ACOS** | ModernBERT Baseline *(Ours)* | — | — | 0.3766 | Single-stage baseline[cite: 5] |
| **Laptop-ACOS** | **TACOS — GLiNER2.5 + Decide (Ours)** | 0.4328 | **0.4466** | **0.4396** | **+8.16 F1** vs literature; **+6.30 F1** vs ModernBERT[cite: 5] |
| **Laptop-ACOS** | **TACOS + Cartesian Augmentation (`_cart`)** | 0.4090 | **0.4622** | 0.4340 | Boosts Implicit Opinion (`EA&IO`) F1 from 0.2815 to **0.3073**[cite: 5] |

### Quadruple Type Breakdown (Explicit vs. Implicit)

| Model (Domain) | `EA & EO` (Explicit) | `IA & EO` (Implicit Aspect) | `EA & IO` (Implicit Opinion) | `IA & IO` (Both Implicit) |
| :--- | :---: | :---: | :---: | :---: |
| **ModernBERT** *(Restaurant)* | 0.5512 | 0.3756 | 0.0620 | 0.2368[cite: 5] |
| **TACOS `_cart`** *(Restaurant)* | **0.6745** | **0.5211** | **0.2984** | **0.4970**[cite: 4] |
| **TACOS `_cart`** *(Laptop)* | **0.5060** | **0.3694** | **0.3073** | **0.2564**[cite: 5] |

> **Key Takeaway:** Across both domains, the two-stage **TACOS** architecture substantially outperforms single-stage encoder baselines (ModernBERT), achieving **58.75 F1** on Restaurant-ACOS (+11.07 F1) and **43.96 F1** on Laptop-ACOS (+6.30 F1)[cite: 4, 5]. Adding dual-threshold Cartesian candidate augmentation (`_cart`: $\tau_{\text{rel}}=0.5$, $\tau_{\text{cart}}=0.6$) yields further gains on Restaurant-ACOS by markedly improving recall and implicit opinion recovery (`EA&IO` F1 jumping from `0.1944` to `0.2984`)[cite: 4].

---

## Repository Structure

```text
├── notebooks/
│   ├── evaluation_modernbert_restaurant.ipynb       # ModernBERT evaluation, threshold tuning & error analysis
│   ├── pipeline_gliner25_cart_restaurant_2.ipynb    # TACOS end-to-end cascade & _cart evaluation (Restaurant)
│   ├── evaluation_tacos_laptop.ipynb                # TACOS cascade evaluation, upper-bound & frequency breakdown
│   └── ...
├── src/
│   ├── models/                                      # ModernBERT & GLiNER2.5-Decide model definitions
│   ├── training/                                    # Training loops & multi-task loss implementations
│   └── utils/                                       # ACOS dataset parsers, string-matching & metrics (acos_report.py)
├── data/                                            # Dataset formatting scripts (Restaurant & Laptop ACOS)
├── requirements.txt
└── README.md

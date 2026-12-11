# ViScanRAG

**ViScanRAG: Evaluating OCR-Based and OCR-Free Multimodal RAG on Degraded Vietnamese Visual-Text Images**  
*(Target venue: TAIMMA 2027, Springer LNCS, Full Paper)*

## Overview

**ViScanRAG** is a reproducible multimodal RAG benchmark built from official test splits of three peer-reviewed Vietnamese VQA datasets and one domain-matched English control. The evaluated release contains **1,092 corpus images** and **600 queries** (`180 Dev / 420 Test`; `315 VI Test / 105 EN Test`, `seed=42`) across **Clean (`1.00x`)**, **Mild (`0.675x`)**, and **Severe (`0.40x`)** synthetic capture degradation.

All experiments in the paper run on a single 12 GB NVIDIA RTX 5070 Ti Laptop GPU using one fixed local 4-bit open-source generator (**Qwen2.5-VL-3B-Instruct**, `$0` API cost).

### Research Questions
- **RQ1 (Retrieval and Domains):** Across Vietnamese book covers (`ViOCRVQA`), infographics (`ViInfographicVQA`), and scene text (`ViTextVQA`) under Clean, Mild, and Severe noise, how does OCR-free `ColQwen2.5` (`P3`) compare against `PaddleOCR` (`P1`), off-the-shelf `Docling/RapidOCR` (`P2a`), and same-backbone `VLM-OCR` (`P2b`)?
- **RQ2 (Diacritics and Language Control):** How much retrieval accuracy do OCR pipelines lose under document-side diacritic removal and Diacritic Error Rate (`DER`), and does image degradation hurt Vietnamese infographics more steeply than matched English infographics?
- **RQ3 (Fusion and QA Propagation):** Under leak-free Dev-to-Test tuning, do score-based (`F-MM`, `F-Z`) or rank-based (`RRF-Fixed`, `RRF-Oracle`, `RRF-Adaptive`) fusion methods outperform single branches, and at Severe noise how much OCR QA error arises during generation versus retrieval?

---

## Benchmark Datasets (`seed = 42`)

| Domain / Role | Dataset & Publication | Corpus Images (Gold / Distractor) | Queries (`30% Dev / 70% Test`) | Evaluation Scope |
| :--- | :--- | :---: | :---: | :--- |
| **Book covers (VI)** | **ViOCRVQA** *(Multimedia Systems, Springer 2025; DOI `10.1007/s00530-025-01696-7`)* | 300 (150 / 150) | 150 (45 / 105) | Retrieval + QA *(cover-title de-contextualized)* |
| **Infographics (VI)** | **ViInfographicVQA** *(AI4Research Workshop @ AAAI, `arXiv:2512.12424`)* | 192 (150 / 42) | 150 (45 / 105) | Retrieval + QA *(single-image test split)* |
| **Scene text (VI)** | **ViTextVQA** *(Expert Systems with Applications, Elsevier 2025; DOI `10.1016/j.eswa.2025.130839`)* | 300 (150 / 150) | 150 (45 / 105) | Retrieval + QA |
| **English Control (EN)** | **ViDoRe InfoVQA** *(WACV 2022 / ICLR 2025; `vidore/infovqa_test_subsampled`)* | 300 (150 / 150) | 150 (45 / 105) | Retrieval-only control *(empty GT answers)* |
| **Total (Paper Release)** | **4 peer-reviewed test splits** | **1,092 (600 / 492)** | **600 (180 / 420)** | **VI Test `n=315`, EN Test `n=105`** |

*Note on optional extensions built into the codebase:* `configs/experiment.yaml`, `src/data/build_public_benchmark.py`, and `src/data/degrade.py` also support optional real-world smartphone receipts (**MC-OCR 2021**, IEEE-RIVF 2021, skipped in the current paper release because the official archive was unavailable locally) and multi-seed degradation (`seeds: [42, 102, 202]`, whereas the current paper reports primary `seed=42`).

---

## Evaluated Systems

- **B0 (Lexical Control):** Okapi BM25 (`k1=1.5`, `b=0.75`, NFC + `underthesea`) over `P1` and `P2b` transcripts, plus document-side `Clean-NoDiacritics` ablation.
- **P1 (Legacy OCR):** `PaddleOCR v3` (`lang=vi/en`) + `BAAI/bge-m3` (384-word chunks, 64-word overlap, exact cosine + page max-pooling).
- **P2a (Off-the-Shelf Layout Parser):** `Docling` (`RapidOCR`, default weights) + `BAAI/bge-m3`.
- **P2b (Modern VLM-OCR):** 4-bit NF4 `Qwen/Qwen2.5-VL-3B-Instruct` (greedy, batch 4, long side <= 768 px, max 384 tokens) + `BAAI/bge-m3`.
- **P3 (OCR-Free Visual Retrieval):** 4-bit NF4 `vidore/colqwen2.5-v0.2` (bfloat16 compute, FP16 CPU patch cache, exact MaxSim late interaction), verified by an FP16 vs. 4-bit NF4 audit on 100 Clean Vietnamese queries.
- **Training-Free Fusion (`P2b + P3`, tuned strictly on VI Dev `n=135`):** `F-MM` (CombSUM Min-Max), `F-Z` (CombSUM Z-score), `RRF-Fixed`, `RRF-Oracle`, and `RRF-Adaptive` (Laplacian sharpness).
- **Fixed Local Generator:** 4-bit `Qwen/Qwen2.5-VL-3B-Instruct` (greedy, max 64 tokens, top-3 contexts, `$0` API cost) evaluated in `native` mode (Clean/Mild/Severe) and `image` mode (Severe).

---

## Repository Structure

```text
ViScanRAG/
├── configs/experiment.yaml                # Benchmark, degradation, retrieval, fusion & QA config
├── data/annotations/                      # benchmark_corpus.csv (1,092 imgs), benchmark_qa.jsonl (600 QA)
├── src/
│   ├── data/                              # download_external.py, build_public_benchmark.py, degrade.py
│   ├── pipelines/                         # common.py, b0_bm25_and_ablations.py, p1_paddleocr.py,
│   │                                      # p2_docling.py, p2b_vlm_ocr.py, p3_colqwen2.py, p4_hybrid_rrf.py
│   ├── generation/                        # open_vlm_generator.py (local Qwen2.5-VL-3B), gemini_generator.py (optional)
│   └── eval/                              # retrieval_metrics.py, qa_metrics.py, analyze_results.py,
│                                          # plot_paper_figures.py, plot_architecture_and_cases.py, export_latex_tables.py
├── scripts/run_package_b_12gb.py          # Staged 12 GB VRAM runner (data, retrieval, extra-seeds, fusion, qa, analysis)
├── results/                               # Held-out Test CSVs, bootstrap CIs, Holm-Bonferroni tests & 300 DPI figures
├── paper/
│   ├── taimma2027_submission/             # English Springer LNCS manuscript (main.tex, references.bib, tables/, figures/)
│   └── taimma2027_submission_vi/          # Vietnamese synchronized manuscript (main_vi.tex)
└── tests/test_end_to_end_mock.py          # End-to-end integration test on isolated temporary data
```

---

## Quick Start

1. **Install dependencies and run the end-to-end mock test:**
   ```bash
   pip install -r requirements.txt
   python -m tests.test_end_to_end_mock
   ```
2. **Build the benchmark (`seed=42`) and generate synthetic degradations:**
   ```bash
   python -m src.data.build_public_benchmark --config configs/experiment.yaml
   python -m src.data.degrade --config configs/experiment.yaml --seeds 42
   ```
3. **Run retrievers, ablations, fusion, local QA, and statistical analysis (12 GB VRAM):**
   ```bash
   python scripts/run_package_b_12gb.py --stage retrieval
   python scripts/run_package_b_12gb.py --stage fusion
   python scripts/run_package_b_12gb.py --stage qa
   python scripts/run_package_b_12gb.py --stage analysis
   ```
   *(To regenerate Holm-Bonferroni paired tests including `combsum_zscore` (`F-Z`) vs. `P3` once cached per-query rankings are present under `artifacts_cache/`, run `python -m src.eval.analyze_results --config configs/experiment.yaml --levels clean mild severe --split test`.)*

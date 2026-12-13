# ViScanRAG Journal Extension — Master Execution Checklist (Branch: `extend`)

**Mục tiêu:** Mở rộng bài hội nghị TAIMMA 2027 thành bài **Journal Q1/Q2** bằng phương pháp **Semi-Supervised Degradation-Invariant QLoRA Adaptation** ($\mathcal{L}_{\text{sup}} + \lambda_1\mathcal{L}_{\text{cons}} + \lambda_2\mathcal{L}_{\text{pseudo}}$) chạy hoàn toàn trên **RTX 4060 Laptop 8 GB VRAM**.

---

## Giai đoạn 1 — Thiết lập Môi trường & Mã nguồn Semi-Supervised
- [x] Tách nhánh `extend` từ nhánh `rewrite` (commit `eceac74`).
- [x] Cài `colpali-engine==0.3.13` + `peft==0.22.0` tương thích `torch 2.13.0+cu126`, `transformers 4.57.6`, `bitsandbytes 0.50.2`.
- [x] Xây dựng pipeline 8 GB VRAM:
  - `src/semi_supervised/build_unlabeled_pool.py` (tích hợp 4 nguồn có paper công bố + lọc `dHash` chống rò rỉ Test).
  - `src/semi_supervised/extract_teacher_and_pseudo.py` (offline Teacher cache + lọc pseudo-query + hard negative mining).
  - `src/semi_supervised/train_qlora_colqwen.py` (QLoRA 4-bit + Bidirectional Patch-MaxSim Consistency + MaxSim InfoNCE).
  - `src/semi_supervised/eval_adapted_colqwen.py` (đánh giá Held-Out Test + 95% CI + paired bootstrap vs `P3`).
  - `scripts/run_semi_supervised_8gb.py` (runner từng giai đoạn).
- [x] Chạy unit test `python -m tests.test_semi_supervised_losses` (PASS 100%).

---

## Giai đoạn 2 — Tái tạo Bộ ảnh Benchmark Gốc (`data/pages/`, 1,092 ảnh × 3 mức)
- [x] Cập nhật script tải tự động đủ 4 bộ nguồn (`ViOCRVQA`, `ViTextVQA`, `ViInfographicVQA`, `ViDoRe InfoVQA-EN`) và dựng lại đúng 1,092 ảnh khớp `data/annotations/benchmark_corpus.csv` (`src/data/rebuild_pages.py`).
- [x] Tải xong 4 bộ nguồn vào `data/external/` và dựng `data/pages/clean/` (1,092/1,092 ảnh).
- [x] Chạy `python -m src.data.degrade --config configs/experiment.yaml --seeds 42` sinh `data/pages/mild/` (1,092 ảnh) và `data/pages/severe/` (1,092 ảnh) — tổng **3,276 ảnh**.
- [x] Xác minh 100% đường dẫn trong `benchmark_corpus.csv` tồn tại đủ trên cả 3 mức `clean / mild / severe` (`1092/1092` mỗi mức).

---

## Giai đoạn 3 — Baseline Zero-Shot `P3` & Smoke Test 8 GB VRAM
- [x] Chạy baseline `P3` zero-shot (`python -m src.semi_supervised.eval_adapted_colqwen --adapter none --tag p3`) → VI NDCG@5 = `0.7582` (Clean), `0.7835` (Mild), `0.7011` (Severe) (`results/semi_supervised_eval_p3.csv`).
- [x] Chạy Smoke Test 32 ảnh (`--stage unlabeled`, `--stage teacher`, `--stage smoke`) xác nhận **`peak_vram_mb = 3,702.0 MB` (~3.6 GB / 8 GB)**, không OOM, cả 3 loss đều hội tụ (`2.6290 → 0.2483`), tốc độ `~1.29 s/ảnh`.

---

## Giai đoạn 4 — Thực nghiệm Chính Semi-Supervised (1,000 ảnh không nhãn có paper công bố)
- [x] Xóa dữ liệu smoke test cũ (`data/unlabeled_vi`, các file unlabeled trong `artifacts_cache/semi_sup`, giữ lại cache Dev).
- [x] Tạo pool ảnh không nhãn $\mathcal{D}_U$ = **1,000 ảnh** từ 3 bộ có paper công bố (`viinfographic_train` 334 + `viocrvqa_train` 334 + `vitextvqa_train` 332, loại sạch tập `test` + lọc `dHash`).
- [x] Chạy `--stage teacher --max-images 1000` (trích 1,000 Teacher clean embeddings + lọc `557/967` (`57.6%`) pseudo-queries + mine Dev hard negatives).
- [x] Train lại & đánh giá đủ 4 chế độ Ablation sau khi vá lỗi **Query Subspace Drift** (đồng bộ `lr = 2e-5`, $\lambda_{\text{pseudo}} = 0.25$, $\lambda_q = 1.0$, $\tau = 0.07$, `--overwrite` trên eval):
  - [x] `sup_only` ($\mathcal{L}_{\text{sup}} + \lambda_q\mathcal{L}_{q\text{-cons}}$): VI NDCG@5 = `0.8057 / 0.8110 / 0.7505` (`p <= 0.0114` vs `P3`)
  - [x] `cons_only` ($\mathcal{L}_{\text{sup}} + \lambda_1\mathcal{L}_{\text{cons}} + \lambda_q\mathcal{L}_{q\text{-cons}}$, **tốt nhất**): VI NDCG@5 = **`0.8149 / 0.8094 / 0.7785`** (Severe `+7.74 pp`, `p = 0.0002` vs `P3`; EN = `0.9468 / 0.9283 / 0.9247`)
  - [x] `pseudo_only` ($\mathcal{L}_{\text{sup}} + \lambda_2\mathcal{L}_{\text{pseudo}} + \lambda_q\mathcal{L}_{q\text{-cons}}$): VI NDCG@5 = **`0.8160` / `0.8064` / `0.7596`**
  - [x] `full` ($\mathcal{L}_{\text{sup}} + \lambda_1\mathcal{L}_{\text{cons}} + \lambda_2\mathcal{L}_{\text{pseudo}} + \lambda_q\mathcal{L}_{q\text{-cons}}$): VI NDCG@5 = `0.7957 / 0.7804 / 0.7478`
- [x] Chạy đường cong Scaling kích thước ảnh không nhãn (`--modes full --unlabeled-size 250` và `500`): `u250` đạt `0.8065 / 0.8070 / 0.7658`, `u500` đạt `0.8015 / 0.8013 / 0.7480`, `u1000` đạt `0.7957 / 0.7804 / 0.7478`.

---

## Giai đoạn 5 — Đánh giá Held-Out Test, Phân tích & Viết Bài Journal
- [x] Đánh giá toàn bộ adapter trên Held-Out Test (`n=315` VI, `n=105` EN) → xuất đủ 7 file `results/semi_supervised_eval_*.csv` (có `R@1`, `NDCG@5`, `95% CI`, `Δ vs P3`, `p_raw_vs_p3`).
- [ ] *(Tùy chọn)* Gộp thêm kết quả đa seed (`102, 202`) và `MC-OCR 2021` (Sim-to-Real) + `p_holm` của `F-Z vs. P3`.
- [x] Vẽ hình mới cho Journal (`fig6_semisup_framework`, `fig7_semisup_ablation_scaling`, `fig8_semisup_domain_recovery` bằng `src/eval/plot_complete_paper_figures.py`).
- [ ] Chuyển bản thảo hoàn chỉnh [main.tex](paper/viscanrag_complete/main.tex) (đã viết xong phần Method + Ablation + Domain/Recovery Analysis + rà soát ref trên template LNCS 18 trang) sang template tạp chí mục tiêu nếu cần (Elsevier `elsarticle` / Springer `sn-jnl`) và nộp bài.

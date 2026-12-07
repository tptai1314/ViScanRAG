# Checklist Kế hoạch Hoàn thành Bài báo: ViScanRAG v2.0 (TAIMMA 2027)

- **Đề tài:** *ViScanRAG: Evaluating OCR-Based and OCR-Free Multimodal RAG on Degraded Vietnamese Visual-Text Images*
- **Định vị:** **Benchmark + Phân tích Thực nghiệm** (Fusion P4 là đóng góp thực nghiệm bổ trợ, tune 100% trên `Dev 30%`, báo cáo trên `Test 70%`).
- **Quy mô v2.0 (`seed=42`):** `500 ảnh / 200 QA` mỗi miền (`ViOCRVQA`, `ViInfographicVQA`, `ViTextVQA`, đối chứng cùng miền `ViDoRe InfoVQA` — đủ 3 mức `Clean/Mild/Severe`, 3 seeds nhiễu) + tập phụ ảnh chụp thật `MC-OCR 2021` (IEEE-RIVF 2021).
- **Trạng thái mã nguồn v2.0:** Đã hoàn thiện & kiểm thử pass 100% (`25` file Python + `test_end_to_end_mock.py` + `22` trích dẫn `references.bib` + `run_viscanrag_t4.ipynb` kèm **smoke-test 20 ảnh thật trên T4**).
- **Mục tiêu:** Hội nghị quốc tế **TAIMMA 2027** (8–10 trang, kỷ yếu dự kiến **Springer CCIS** — xác minh CFP & double-blind tại `taimma-conf.org`).
- **Hạ tầng tối ưu:** GPU T4 16GB (`float16`, Google Colab / Kaggle) + `Qwen2.5-VL-3B-Instruct` (mã nguồn mở) + `Gemini 2.5 Flash` (Cross-Family Judge).

---

## 1. Tóm tắt Bộ dữ liệu Chính thức (`seed=42`)

| Miền / Vai trò | Dataset & Bài báo công bố | Corpus ảnh (`test`) | Truy vấn QA (`test`) | Chế độ nhiễu |
| :--- | :--- | :---: | :---: | :--- |
| **Text / Font in ấn** | `ViOCRVQA` *(Multimedia Systems 2025, UIT — DOI `10.1007/s00530-025-01696-7`)* | 150 ảnh | 60 QA | `Clean → Mild → Severe` |
| **Biểu đồ / Bố cục** | `ViInfographicVQA` *(AAAIW 2026, AI VIETNAM Lab & NEU — `arXiv:2512.12424`)* | 150 ảnh | 60 QA | `Clean → Mild → Severe` |
| **Scene Text / Nền phức tạp** | `ViTextVQA` *(Expert Systems with Applications 2025, UIT — DOI `10.1016/j.eswa.2025.130839`)* | 150 ảnh | 60 QA | `Clean → Mild → Severe` |
| **Control Tiếng Anh** | `ViDoRe DocVQA` *(ICLR 2025 / WACV 2021)* | 100 trang PDF | 100 QA | `Clean → Severe` |
| **Tổng cộng** | **4 bộ dữ liệu có bài báo công bố** | **550 ảnh** | **280 QA** | |

- **Quy ước đầu ra xếp hạng (`artifacts_cache/rankings_{pipeline}_{level}.jsonl`):** Quy chuẩn P1–P4 về cấp độ ảnh (`image_id`, `score`, `rank`); với P1/P2 (chunk-based), lấy max-pooling điểm các chunk thuộc cùng ảnh.
- **Tối ưu GPU T4 16GB:** `ColQwen2` chạy 4-bit (`bitsandbytes`, `nf4`, `float16`), batch size 2–4, lưu cache OCR text / Markdown / embeddings ra đĩa ngay sau từng mức nhiễu.

---

## 2. Checklist Thực thi Từ Hiện tại Đến Khi Nộp Bài

### Giai đoạn 0: Khởi tạo & Chuẩn hóa Nguồn dữ liệu
- [x] Dựng khung repo `ViScanRAG`, `.gitignore`, `requirements.txt`, `configs/experiment.yaml`
- [x] Tải và xác thực 4 bộ dữ liệu có bài báo phản biện (`ViOCRVQA`, `ViInfographicVQA`, `ViTextVQA`, `ViDoRe DocVQA`)
- [x] Loại bỏ dữ liệu không đúng nguồn (`DThai/mcocr`) và đối chiếu chính xác DOI / đơn vị tác giả
- [x] Soạn và biên dịch bản đề xuất gửi GVHD (`PROPOSAL_SUMMARY.md` & `paper/proposal_summary.pdf`)
- [ ] Tải bổ sung PDF các bài báo gốc còn thiếu vào `paper/references/` (`ViInfographicVQA` `arXiv:2512.12424`, `ColPali/ViDoRe` `arXiv:2407.01449`, `VisRAG`, `Docling`, `Augraphy`)
- [ ] Gửi `paper/proposal_summary.pdf` cho GVHD để chốt phạm vi RQ1–RQ3 và định hướng P4
- [ ] Đẩy các commit mới nhất lên GitHub (`git push origin main`)

### Giai đoạn 1: Chốt Benchmark v1.0 & Sinh nhiễu bản Scan *(Tuần 1 — Đã hoàn tất)*
- [x] Trích tập con `clean` cố định `seed=42` (`550 ảnh` trong `data/pages/clean/`, `benchmark_corpus.csv`, `benchmark_qa.jsonl`)
- [x] Nâng cấp `src/data/build_public_benchmark.py`:
  - [x] Áp dụng **Query De-contextualization** cho `ViOCRVQA` (ghép chính `Title` gốc của ảnh trong dataset vào câu hỏi về tác giả/NXB/dịch giả để có thể truy xuất giữa 150 bìa sách, chống lộ đáp án trong tiêu đề, giữ nguyên 100% đáp án gốc)
  - [x] Siết bộ lọc `is_retrievable_query` cho `ViTextVQA` và `ViInfographicVQA` để loại các câu mơ hồ chứa từ chỉ định (*"quán này"*, *"bức hình này"*, *"tấm bảng này"*)
- [x] Rà soát & kiểm định `data/annotations/benchmark_qa.jsonl` → chốt khóa **Benchmark v1.0** (`550 ảnh corpus + 280 QA`, 0 ca lộ đáp án)
- [x] Chạy `python -m src.data.degrade --config configs/experiment.yaml` tạo đủ `550` ảnh `data/pages/mild/` và `550` ảnh `data/pages/severe/` (`seed=42`, chế độ `OpenCV` deterministic)
- [x] Xuất ảnh lưới kiểm tra trực quan (`Clean | Mild | Severe`) cho 3 miền tiếng Việt + 1 mẫu tiếng Anh (`results/figures/degradation_samples.png`) và xác nhận trực quan đạt yêu cầu

### Giai đoạn 2: Xây dựng & Chạy 3 Pipeline Retrieval P1, P2, P3 *(Tuần 2)*
- [ ] **P1 (`PaddleOCR + BGE-M3`):**
  - [x] Viết `src/pipelines/common.py` và `src/pipelines/p1_paddleocr.py` (hỗ trợ cả PaddleOCR v2/v3, cache OCR từng ảnh, tự tính `DER` và xếp hạng `BGE-M3`)
  - [ ] Chạy P1 trên `Clean / Mild / Severe`, cache văn bản OCR vào `artifacts_cache/ocr_p1/`, đo tốc độ (`s/ảnh`) và xuất `results/der_p1_summary.csv` + `artifacts_cache/rankings_p1_{level}.jsonl`
- [ ] **P2 (`Docling + BGE-M3`):**
  - [x] Viết `src/pipelines/p2_docling.py` (`InputFormat.IMAGE` → Markdown, cache từng ảnh, tính `DER` và xếp hạng `BGE-M3`)
  - [ ] Chạy P2 trên `Clean / Mild / Severe`, xuất `artifacts_cache/rankings_p2_{level}.jsonl` và `results/der_p2_summary.csv`
- [ ] **P3 (`ColQwen2` 4-bit trên GPU T4 16GB):**
  - [x] Viết `src/pipelines/p3_colqwen2.py` và notebook chạy trọn gói Colab/Kaggle `notebooks/run_viscanrag_t4.ipynb`
  - [ ] Chạy P3 trên GPU T4 16GB: encode toàn bộ ảnh `Clean / Mild / Severe` (4-bit `nf4`), lưu embeddings, chạy MaxSim trên 280 QA và xuất `artifacts_cache/rankings_p3_{level}.jsonl` + log VRAM/latency

### Giai đoạn 3: Chạy Pipeline Đề xuất P4 (Hybrid RRF) & Ablation *(Đầu Tuần 3)*
- [x] Nâng cấp `src/pipelines/p4_hybrid_rrf.py` hỗ trợ chạy ablation trọng số $w \in \{0.2, 0.3, 0.4, 0.5, 0.6, 0.7\}$ cho `P2 + P3` và `P1 + P3`, kèm biến thể **Quality-Aware Adaptive RRF (`p4_adaptive`)** theo độ nét Laplacian, tự xuất 4 bảng CSV (`retrieval_summary.csv`, `rrf_ablation.csv`, `ablation_by_domain.csv`, `en_vs_vi_control.csv`)
- [ ] Chạy `python -m src.pipelines.p4_hybrid_rrf --config configs/experiment.yaml` ngay sau khi có đủ `rankings_p1/p2/p3_*.jsonl`

### Giai đoạn 4: Đánh giá End-to-End QA & Chi phí Hệ thống *(Cuối Tuần 3)*
- [x] Viết `src/generation/gemini_generator.py` gọi `Gemini 2.5 Flash` (`temperature=0.0`, `top_k_context=3`), tính `ANLS`, `LLM-as-a-Judge (1–5)`, log token/latency và tự xuất `results/main_results.csv` + `results/human_eval_30_samples.csv`
- [ ] Chạy `gemini_generator.py` cho P1–P4 trên `Clean / Mild / Severe` (yêu cầu `GEMINI_API_KEY`)
- [ ] Chấm tay độc lập **30 mẫu ngẫu nhiên** trong `results/human_eval_30_samples.csv` để đo độ đồng thuận người chấm vs LLM-as-a-Judge (Cohen's Kappa / Spearman)
- [ ] Hoàn thiện bảng đánh đổi hiệu năng (`results/system_cost_latency.csv`: indexing time, query latency, VRAM, API cost)

### Giai đoạn 5: Phân tích Lỗi, Kiểm định Thống kê & Vẽ Biểu đồ *(Đầu Tuần 4)*
- [x] Viết `src/eval/analyze_results.py` (kiểm định paired bootstrap `significance_tests.csv`, độ dốc EN vs VI `en_vs_vi_slope.csv`, bảng `system_cost_latency.csv`, đồng thuận người chấm–LLM và tự lọc 30 ca lỗi `error_cases_30.csv`)
- [x] Viết `src/eval/plot_paper_figures.py` tự động xuất 300 DPI PNG + PDF vector cho Figure 2 (Degradation Curves + EN vs VI), Figure 3 (Domain Breakdown + RRF Ablation), Figure 4 (DER + Accuracy–Latency Trade-Off)
- [x] Viết `src/eval/plot_architecture_and_cases.py` và xuất xong **Figure 1** (`paper/figures/fig1_architecture.{pdf,png}`) + script vẽ tự động **Figure 5** (Case study định tính từ `error_cases_30.csv`)
- [x] Viết `src/eval/export_latex_tables.py` tự động xuất 4 bảng LaTeX booktabs (`paper/tables/tab_*.tex`, tự in đậm giá trị tốt nhất và gắn `$^*$` cho `p < 0.05`)
- [ ] Chạy `analyze_results.py`, `plot_paper_figures.py`, `plot_architecture_and_cases.py` và `export_latex_tables.py` trên kết quả thực nghiệm thật sau khi xong Giai đoạn 2–4
- [ ] Rà soát & dán nhãn thủ công **30 ca sai điển hình** trong `results/error_cases_30.csv` lập bảng **Error Taxonomy**

### Giai đoạn 6: Viết Bản thảo LaTeX TAIMMA 2027 (8–10 trang) *(Giữa Tuần 4)*
- [x] Tạo khung bản thảo `paper/main.tex` và file trích dẫn đã kiểm chứng DOI/arXiv `paper/references.bib` (10 tài liệu lõi)
- [ ] Tải template chính thức **Springer CCIS / LNCS** (`llncs.cls`) và xác nhận quy định ẩn danh (double-blind), giới hạn trang & hạn nộp trên `taimma-conf.org`
- [ ] Điền số liệu thực nghiệm thật vào `paper/main.tex` (thay toàn bộ mốc `[TBD]`), viết sâu Section 5 (Results & Analysis) trả lời trực tiếp RQ1–RQ3, Ablation RRF, EN vs VI, Latency–VRAM–Cost và Error Taxonomy
- [ ] Hoàn thiện Abstract, Limitations & Conclusion, biên dịch sạch `paper/main.pdf` (8–10 trang, 0 lỗi, 0 overflow)

### Giai đoạn 7: Rà soát Phản biện, Đóng gói Tái lập & Nộp bài *(Cuối Tuần 4)*
- [ ] Đối chiếu chéo 100% số liệu giữa `results/*.csv`, bảng LaTeX, biểu đồ và văn bản (không sai lệch chữ số)
- [ ] Chạy vòng tự phản biện (pre-submission audit): kiểm tra chặt chẽ thực nghiệm, thống kê, văn phong tiếng Anh học thuật, tính tự đầy đủ của hình/bảng và quy chuẩn ẩn danh
- [ ] Làm sạch repo GitHub công khai (chỉ chứa code, `configs/experiment.yaml`, script lọc & sinh nhiễu, `README.md` hướng dẫn tái lập từng bước — tuân thủ bản quyền 4 dataset gốc)
- [ ] Gửi bản thảo `paper/main.pdf` cho GVHD duyệt lần cuối và chỉnh sửa hoàn thiện
- [ ] Nộp bài chính thức lên hệ thống hội nghị **TAIMMA 2027** trước hạn chót

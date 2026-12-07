# Checklist Kế hoạch Hoàn thành Bài báo: ViScanRAG (TAIMMA 2027)

- **Đề tài:** *ViScanRAG: Evaluating OCR-Based and OCR-Free Multimodal RAG on Degraded Vietnamese Documents*
- **Nguyên tắc dữ liệu:** Sử dụng **100% bộ dữ liệu có bài báo phản biện đã công bố** (chuyển đổi sang chuẩn Retrieval-QA giống *ViDoRe* / *VisRAG* ICLR 2025), **không dùng dữ liệu tự thu thập hay nguồn chưa xác thực**.
- **Mục tiêu:** Hội nghị quốc tế **TAIMMA 2027** (8–10 trang, kỷ yếu dự kiến **Springer CCIS** — xác minh CFP & deadline tại `taimma-conf.org`).
- **Hạ tầng tối ưu:** GPU T4 16GB (Google Colab / Kaggle miễn phí) + `Gemini 2.5 Flash API`.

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
  - [ ] Viết `src/pipelines/p1_paddleocr.py` chạy `PaddleOCR (lang='vi')` trên `Clean / Mild / Severe`, cache văn bản OCR vào `artifacts_cache/ocr_p1/`
  - [ ] Đo tốc độ lập chỉ mục (`s/ảnh`) và tính **Diacritic Error Rate (`DER`)** giữa OCR bản `Clean` vs `Mild`/`Severe` (trả lời RQ3)
  - [ ] Encode văn bản P1 bằng `BAAI/bge-m3`, max-pooling về cấp ảnh, xuất `artifacts_cache/rankings_p1_{level}.jsonl` và tính `Recall@1/5, NDCG@5`
- [ ] **P2 (`Docling + BGE-M3`):**
  - [ ] Viết `src/pipelines/p2_docling.py` chạy `Docling` (`InputFormat.IMAGE` → Markdown giữ bảng/bố cục) trên `Clean / Mild / Severe`, cache vào `artifacts_cache/md_p2/`
  - [ ] Encode Markdown P2 bằng `BAAI/bge-m3`, xuất `artifacts_cache/rankings_p2_{level}.jsonl`, đo `Recall@1/5, NDCG@5` và latency
- [ ] **P3 (`ColQwen2` 4-bit trên GPU T4 16GB):**
  - [ ] Viết `src/pipelines/p3_colqwen2.py` và notebook chạy Colab/Kaggle `notebooks/run_p3_colqwen2_t4.ipynb`
  - [ ] Encode toàn bộ ảnh `Clean / Mild / Severe` bằng `vidore/colqwen2-v1.0` (4-bit `nf4`), lưu embeddings ra đĩa, ghi log VRAM & `indexing_time (s/ảnh)`
  - [ ] Chạy truy vấn MaxSim cho 280 câu hỏi × 3 mức nhiễu, xuất `artifacts_cache/rankings_p3_{level}.jsonl`, đo `query_latency (ms)` và `Recall@1/5, NDCG@5`

### Giai đoạn 3: Chạy Pipeline Đề xuất P4 (Hybrid RRF) & Ablation *(Đầu Tuần 3)*
- [ ] Chạy `src/pipelines/p4_hybrid_rrf.py` kết hợp `P2 + P3` (`k=60`) trên `Clean / Mild / Severe`
- [ ] Chạy **Ablation trọng số** $w \in \{0.2, 0.3, 0.4, 0.5, 0.6, 0.7\}$ và so sánh tổ hợp `P1 + P3` vs `P2 + P3`
- [ ] Tổng hợp bảng Retrieval toàn cục (`results/retrieval_summary.csv`), bảng theo từng miền tiếng Việt (`results/ablation_by_domain.csv`) và bảng đối chứng **EN vs. VI** (`results/en_vs_vi_control.csv`, `ViDoRe DocVQA` `Clean` vs `Severe`)
- [ ] *(Tùy chọn theo góp ý GVHD)* Thử nghiệm mở rộng **Quality-Aware Adaptive Fusion** (điều chỉnh trọng số $w$ tự động theo độ nét ảnh / điểm tin cậy OCR)

### Giai đoạn 4: Đánh giá End-to-End QA & Chi phí Hệ thống *(Cuối Tuần 3)*
- [ ] Viết `src/generation/gemini_generator.py` gọi `Gemini 2.5 Flash` (`temperature=0.0`, `top_k_context=3`) cố định chung cho P1–P4
- [ ] Chạy sinh câu trả lời cho toàn bộ P1–P4 trên `Clean / Mild / Severe`, cache output + log số token & chi phí API
- [ ] Tính `ANLS` toàn bộ cấu hình bằng `src/eval/qa_metrics.py`
- [ ] Chạy đánh giá `LLM-as-a-Judge (1–5)` bằng `Gemini 2.5 Flash` (ẩn danh tên pipeline)
- [ ] Chấm tay độc lập **30 mẫu ngẫu nhiên** để đo độ đồng thuận người chấm vs LLM-as-a-Judge (Cohen's Kappa / Spearman)
- [ ] Xuất bảng kết quả tổng hợp (`results/main_results.csv`) và bảng đánh đổi hiệu năng (`results/system_cost_latency.csv`: indexing time, query latency, VRAM, API cost)

### Giai đoạn 5: Phân tích Lỗi, Kiểm định Thống kê & Vẽ Biểu đồ *(Đầu Tuần 4)*
- [ ] Thực hiện kiểm định ý nghĩa thống kê (paired bootstrap / Wilcoxon signed-rank test) giữa P4 và các baseline P1–P3
- [ ] Trích và phân loại **30 ca sai điển hình** lập bảng **Error Taxonomy** (lỗi mất/nhầm dấu `DER`, vỡ bố cục/biểu đồ, ảnh mờ vượt ngưỡng, lỗi Generator)
- [ ] Vẽ bộ hình ảnh chuẩn bài báo (300 DPI / PDF vector) lưu vào `results/figures/`:
  - [ ] **Figure 1:** Sơ đồ kiến trúc ViScanRAG (4 Pipeline P1–P4 + quy trình suy giảm bản scan)
  - [ ] **Figure 2:** Degradation Curve (`Clean → Mild → Severe`) so sánh P1–P4 và đối chứng độ dốc tụt hiệu năng **Tiếng Việt vs. Tiếng Anh**
  - [ ] **Figure 3:** Hiệu năng theo từng miền (`ViOCRVQA`, `ViInfographicVQA`, `ViTextVQA`) & đường cong Ablation trọng số $w$ của RRF
  - [ ] **Figure 4:** Case study định tính minh họa lỗi dấu OCR (`DER`) vs ColQwen2 vs Hybrid RRF

### Giai đoạn 6: Viết Bản thảo LaTeX TAIMMA 2027 (8–10 trang) *(Giữa Tuần 4)*
- [ ] Tải template chính thức **Springer CCIS / LNCS** và xác nhận quy định ẩn danh (double-blind), giới hạn trang & hạn nộp trên `taimma-conf.org`
- [ ] Dựng `paper/main.tex` và `paper/references.bib` (trích dẫn đầy đủ DOI chính thức: *ViOCRVQA*, *ViTextVQA*, *ViInfographicVQA*, *ColPali/ViDoRe*, *DocVQA*, *VisRAG*, *Docling*, *PaddleOCR*, *BGE-M3*, *Augraphy*, *Vintern-1B*)
- [ ] Viết **Section 1 — Introduction:** Bối cảnh, 2 khoảng trống tiếng Việt, RQ1–RQ3, tóm tắt 3 đóng góp chính
- [ ] Viết **Section 2 — Related Work:** OCR-based vs OCR-free Multimodal RAG, Document Degradation Robustness, Vietnamese VQA/OCR Benchmarks
- [ ] Viết **Section 3 — Benchmark & Methodology:** Chuyển đổi 4 bộ dữ liệu công bố, Query De-contextualization, mô hình suy giảm 3 mức, kiến trúc P1–P4, Weighted RRF & chỉ số `DER`
- [ ] Viết **Section 4 — Experimental Setup:** Cấu hình mô hình, 4-bit quantization, kiểm soát biến, phần cứng & chi phí
- [ ] Viết **Section 5 — Results & Analysis:** Trả lời trực tiếp RQ1, RQ2, RQ3; Ablation RRF; đối chứng EN vs VI; bảng Latency–VRAM–Cost; Error Taxonomy (30 ca)
- [ ] Viết **Section 6 — Limitations & Conclusion:** Thảo luận giới hạn (nhiễu giả lập vs bản chụp thật, quy mô mẫu) và hướng phát triển
- [ ] Viết **Abstract** sau cùng (đủ bối cảnh, phương pháp, số liệu nổi bật) và biên dịch sạch `paper/main.pdf` (0 lỗi, 0 overflow)

### Giai đoạn 7: Rà soát Phản biện, Đóng gói Tái lập & Nộp bài *(Cuối Tuần 4)*
- [ ] Đối chiếu chéo 100% số liệu giữa `results/*.csv`, bảng LaTeX, biểu đồ và văn bản (không sai lệch chữ số)
- [ ] Chạy vòng tự phản biện (pre-submission audit): kiểm tra chặt chẽ thực nghiệm, thống kê, văn phong tiếng Anh học thuật, tính tự đầy đủ của hình/bảng và quy chuẩn ẩn danh
- [ ] Làm sạch repo GitHub công khai (chỉ chứa code, `configs/experiment.yaml`, script lọc & sinh nhiễu, `README.md` hướng dẫn tái lập từng bước — tuân thủ bản quyền 4 dataset gốc)
- [ ] Gửi bản thảo `paper/main.pdf` cho GVHD duyệt lần cuối và chỉnh sửa hoàn thiện
- [ ] Nộp bài chính thức lên hệ thống hội nghị **TAIMMA 2027** trước hạn chót

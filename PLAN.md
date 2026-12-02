# Kế hoạch Thực thi 4 Tuần: ViScanRAG (TAIMMA 2027)

- **Đề tài:** *ViScanRAG: Evaluating OCR-Based and OCR-Free Multimodal RAG on Degraded Vietnamese Documents*
- **Mục tiêu:** Hội nghị TAIMMA 2027 (8–10 trang, chuẩn Springer LNNS / IEEE — cần xác minh CFP & deadline)
- **Hạ tầng tối ưu:** GPU T4 16GB (Google Colab / Kaggle miễn phí) + `Gemini 2.5 Flash API`
- **Thời lượng:** 4 tuần (28 ngày)

---

## 1. Quy ước Dữ liệu & Chiến lược Chạy trên T4 16GB

### 1.1. Định dạng dữ liệu chuẩn
- **Bộ câu hỏi (`data/annotations/qa_150.jsonl`):** 150 câu hỏi duyệt tay (50 `text`, 50 `table`, 50 `chart`), mỗi dòng có cấu trúc:
  ```json
  {
    "qid": "fin_001",
    "doc_id": "finance_bctc_vnm_2024",
    "domain": "finance",
    "q_type": "table",
    "question": "Tổng doanh thu thuần năm 2024 tăng bao nhiêu phần trăm so với năm 2023?",
    "answer": "4.2%",
    "evidence_pages": [12]
  }
  ```
- **Xếp hạng truy hồi thống nhất (`artifacts_cache/rankings_{pipeline}_{level}.jsonl`):** Quy chuẩn toàn bộ P1–P4 về cấp độ trang `(doc_id, page_num)` để đánh giá công bằng giữa chunk-based (P1/P2, dùng max-pooling điểm các chunk thuộc trang) và page-based (P3).

### 1.2. Tối ưu VRAM & Caching
- **Tách pha & lưu cache:** Lưu toàn bộ OCR text (`P1`), Markdown (`P2`) và embeddings (`BGE-M3`, `ColQwen2`) ra đĩa sau từng mức nhiễu để tránh mất dữ liệu khi Colab ngắt phiên.
- **Chạy `ColQwen2` trên T4 16GB:** Dùng `bitsandbytes` 4-bit (`nf4`, `float16`), batch size 2–4, gọi `torch.cuda.empty_cache()` định kỳ sau mỗi 50 trang.
- **Generator cố định (`Gemini 2.5 Flash`):**
  - P1/P2: gửi Top-3 text/Markdown chunks.
  - P3: gửi Top-3 ảnh trang.
  - P4: gửi Top-3 ảnh trang kèm Markdown trích từ P2 (và chạy ablation P4 chỉ gửi ảnh để tách riêng đóng góp Retrieval).

---

## 2. Lộ trình Thực thi Chi tiết (28 Ngày)

### Tuần 1: Hạ tầng, Thu thập PDF, Sinh nhiễu & Bộ 150 QA (Ngày 1 – 7)

| Ngày | Công việc cụ thể | Đầu ra (Milestone) | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Ngày 1** | Dựng khung repo `ViScanRAG`, `requirements.txt`, `configs/experiment.yaml`, script nền tảng Tuần 1. | Repo & smoke test chạy xanh. | [x] |
| **Ngày 2–3** | Thu thập **45–50 PDF tiếng Việt** (~350 trang: ~15 Báo cáo tài chính, ~15 Văn bản pháp luật, ~15–20 Giáo trình/Báo cáo kỹ thuật). | `data/raw_pdfs/` đủ ~350 trang + `docs_manifest.csv`. | [ ] |
| **Ngày 4** | Chạy `pdf_to_images.py` (Clean 200 DPI) và `degrade.py` tạo **Mild** (135 DPI, ±3°, JPEG 60%) và **Severe** (80 DPI, Gaussian blur, ±7°, noise + shadow, `seed=42`). | 1,050 ảnh trang (350 × 3 mức) + kiểm tra trực quan. | [ ] |
| **Ngày 5–7** | Chạy `qa_helper.py` sinh ứng viên QA bằng Gemini → **Tự duyệt tay** chọn **150 câu hỏi vàng** (50 Text, 50 Table, 50 Chart). Chụp thêm **10–15 trang mẫu bằng điện thoại** cho sanity check. | `data/annotations/qa_150.jsonl` + `data/real_phone_scans/`. | [ ] |

### Tuần 2: Chạy P1, P2 & Bắt đầu P3 trên T4 16GB (Ngày 8 – 14)

| Ngày | Công việc cụ thể | Đầu ra (Milestone) | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Ngày 8–10** | **P1 (`PaddleOCR + BGE-M3`):** Chạy PaddleOCR (`vi`) trên Clean/Mild/Severe, đo `CER`/`WER`/`DER` (lỗi dấu tiếng Việt), chunking + `BGE-M3`, tính Page-level `Recall@1/5, NDCG@5` và `indexing_time`. | Cache OCR P1 + `rankings_p1_*.jsonl` + bảng Retrieval P1. | [ ] |
| **Ngày 11–12** | **P2 (`Docling + BGE-M3`):** Chạy `Docling` xuất Markdown giữ bảng trên 3 mức, chunking theo cấu trúc Markdown + `BGE-M3`, xuất Page-level Retrieval & latency. | Cache Markdown P2 + `rankings_p2_*.jsonl` + bảng Retrieval P2. | [ ] |
| **Ngày 13–14** | **P3 (`ColQwen2` 4-bit trên T4):** Cài `colpali-engine` + `vidore/colqwen2-v1.0` (4-bit), encode 350 trang × 3 mức, lưu embeddings ra đĩa, ghi log VRAM & indexing time. | Embeddings P3 cache xong cho 3 mức nhiễu. | [ ] |

### Tuần 3: Hoàn tất P3, P4 (Hybrid RRF), Generator & Metrics (Ngày 15 – 21)

| Ngày | Công việc cụ thể | Đầu ra (Milestone) | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Ngày 15** | Truy vấn MaxSim cho **P3** trên 150 QA × 3 mức, ghi log `query_latency (ms)` và tính `Recall@1/5, NDCG@5`. | `rankings_p3_*.jsonl` + so sánh sơ bộ RQ1 & RQ2. | [ ] |
| **Ngày 16–17** | **P4 (`Hybrid RRF`):** Kết hợp `P2` + `P3` bằng `src/pipelines/p4_hybrid_rrf.py` (`k=60`), chạy **Ablation trọng số** $w \in \{0.2, 0.3, 0.4, 0.5, 0.6, 0.7\}$ và so sánh với `P1 + P3`. | `rankings_p4_*.jsonl` + bảng Ablation trọng số RRF. | [ ] |
| **Ngày 18–20** | **End-to-End QA (`Gemini 2.5 Flash`):** Chạy 4 Pipelines × 3 Mức × 150 QA (= 1,800 lượt gọi), tính `ANLS` + `LLM-as-a-Judge (1–5)` + chấm tay 30 mẫu kiểm tra đồng thuận. Tách bảng kết quả theo **Text / Table / Chart** (RQ3). | `results/main_results.csv` & `results/ablation_by_type.csv`. | [ ] |
| **Ngày 21** | **Sanity Check & Control:** Chạy 4 pipeline trên 10–15 trang chụp điện thoại thật (Sim-to-Real). *(Tùy chọn)* Chạy thêm 100 mẫu tiếng Anh `ViDoRe` (Clean vs. Severe) để đối chiếu EN vs. VI. | Bảng Sim-to-Real (+ Control EN vs. VI nếu chạy). | [ ] |

### Tuần 4: Error Analysis, Vẽ Biểu đồ & Viết Bài báo (Ngày 22 – 28)

| Ngày | Công việc cụ thể | Đầu ra (Milestone) | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Ngày 22–23** | Trích **30 ca sai điển hình** phân loại lỗi tiếng Việt (mất dấu, vỡ bảng, sót biểu đồ, bóng đổ/nhiễu nền, lỗi suy luận). Vẽ **Figure 1(a)** (Degradation Curve), **Figure 1(b)** (Kiến trúc 4 Pipeline + Hybrid RRF), biểu đồ theo loại nội dung và Accuracy–Latency/Cost. | `results/figures/` (300 DPI `.pdf`/`.png`) + bảng Error Taxonomy. | [ ] |
| **Ngày 24–26** | Viết bản thảo LaTeX **8–10 trang** chuẩn TAIMMA 2027 (thứ tự: Sec 3 → Sec 4 → Sec 5 → Sec 1 → Sec 2 → Sec 6 & Abstract). Dẫn 4 anchor papers: *ColPali*, *VisRAG*, *Docling*, *Augraphy*. | `paper/main.pdf` hoàn chỉnh 8–10 trang. | [ ] |
| **Ngày 27–28** | Đối chiếu 100% số liệu giữa bảng, biểu đồ và văn bản; rà soát tiếng Anh học thuật & template CFP; làm sạch repo GitHub công bố `qa_150.jsonl` và script tạo nhiễu. | Bản PDF sẵn sàng nộp + GitHub reproducibility package. | [ ] |

---

## 3. Khung Bài báo Dự kiến (8–10 trang)

| Section | Nội dung chính | Dung lượng |
| :--- | :--- | :---: |
| **1. Introduction** | Ví dụ lỗi thực tế ở Figure 1(a); khoảng trống nghiên cứu tiếng Việt + scan degradation; 3 đóng góp chính kèm số liệu. | ~1.2 trang |
| **2. Related Work** | Text RAG, Layout-Aware Parsing (`Docling`), OCR-Free Visual Retrieval (`ColPali`/`VisRAG`), Document Degradation (`Augraphy`). | ~1.0 trang |
| **3. Dataset & Degradation** | 45–50 PDF tiếng Việt (~350 trang), phân bố 150 QA và quy trình sinh 3 mức nhiễu (Clean/Mild/Severe). | ~1.2 trang |
| **4. Methodology** | Chi tiết P1–P4 (Figure 1(b)), công thức Weighted RRF và thiết lập Generator cố định. | ~1.5 trang |
| **5. Experiments & Results** | Trả lời RQ1–RQ3: Bảng tổng hợp chính, đường cong suy giảm, phân tích theo Text/Table/Chart, bảng Latency/Cost, Ablation RRF, Sim-to-Real & Error Analysis 30 ca sai. | ~2.5 trang |
| **6. Conclusion & Limitations** | Khuyến nghị thực tế ("khi nào dùng gì"), giới hạn nghiên cứu và hướng mở rộng. | ~0.6 trang |

---

## 4. Checklist Chống Phản biện Bắt lỗi

- [ ] **So sánh công bằng:** Mọi pipeline đánh giá Retrieval ở **Page-level** và cố định cùng 1 Generator (`Gemini 2.5 Flash`).
- [ ] **Bằng chứng đặc thù tiếng Việt:** Có số liệu định lượng tỷ lệ lỗi dấu (`DER`) tăng theo mức nhiễu và % đóng góp vào 30 ca lỗi QA.
- [ ] **Sim-to-Real Sanity Check:** Có 10–15 trang chụp điện thoại thật để xác thực kết quả giả lập `Augraphy`.
- [ ] **Đánh đổi hệ thống:** Báo cáo đủ Indexing time (s/trang), Query latency (ms), VRAM/Cost.
- [ ] **Tái lập:** Cố định seed tạo nhiễu, công bố `qa_150.jsonl`, script tạo nhiễu và prompt Generator/Judge trên GitHub.

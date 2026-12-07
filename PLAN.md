# Kế hoạch Thực thi 4 Tuần: ViScanRAG (100% Published Datasets — TAIMMA 2027)

- **Đề tài:** *ViScanRAG: Evaluating OCR-Based and OCR-Free Multimodal RAG on Degraded Vietnamese Documents*
- **Nguyên tắc dữ liệu:** Sử dụng **100% bộ dữ liệu học thuật đã công bố** (chuyển đổi sang chuẩn Retrieval-QA giống *ViDoRe* / *VisRAG* ICLR 2025), **không dùng dữ liệu tự thu thập**.
- **Mục tiêu:** Hội nghị TAIMMA 2027 (8–10 trang, chuẩn Springer LNNS / IEEE — xác minh CFP & deadline).
- **Hạ tầng tối ưu:** GPU T4 16GB (Google Colab / Kaggle miễn phí) + `Gemini 2.5 Flash API`.

---

## 1. Thiết kế Bộ dữ liệu Công bố (Published-Benchmark Conversion Protocol)

| Miền / Vai trò | Dataset gốc (đã công bố) | Corpus ảnh (`test` split) | Truy vấn QA (`test` split) | Áp dụng nhiễu |
| :--- | :--- | :---: | :---: | :--- |
| **Text / Font in ấn** | `ViOCRVQA` *(UIT, 2024)* | 150–200 ảnh | 50–75 Retrievable QA gốc | `Clean → Mild → Severe` |
| **Biểu đồ / Bố cục** | `ViInfographicVQA` *(UIT, 2024/2025)* | 150–200 ảnh | 50–75 Retrievable QA gốc | `Clean → Mild → Severe` |
| **Scene Text / Nền phức tạp** | `ViTextVQA` *(UIT, 2024)* | 150–200 ảnh | 50–75 Retrievable QA gốc | `Clean → Mild → Severe` |
| **Real-World Scan (Sim-to-Real)** | `MC-OCR 2021` *(RIVF 2021)* | 50–100 hóa đơn thật | 30–50 QA trích xuất thông tin | Giữ nguyên ảnh chụp thật |
| **Control Tiếng Anh** | `ViDoRe DocVQA` *(ICLR 2025)* | 100 trang PDF | 100 QA gốc | `Clean → Severe` |

### Quy tắc lọc Retrievable Queries (Tránh câu hỏi mơ hồ)
- Giữ nguyên **100% ảnh, câu hỏi và đáp án chuẩn** từ tập `test` của các bộ dữ liệu gốc.
- Lọc bỏ các câu hỏi quá chung chung không thể truy xuất trong kho ảnh (ví dụ: *"Cuốn sách này tên gì?"*, *"Màu nền là gì?"*), chỉ giữ các câu hỏi có thực thể/từ khóa định danh rõ ràng (ví dụ có tên tác giả/tiêu đề/chủ đề/đơn vị cụ thể) để phép đo `Recall@1/5, NDCG@5` phản ánh đúng năng lực Retrieval.

---

## 2. Quy ước Dữ liệu & Tối ưu GPU T4 16GB

- **Định dạng chung (`data/annotations/benchmark_qa.jsonl`):**
  ```json
  {
    "qid": "viocrvqa_001",
    "source_dataset": "viocrvqa",
    "image_id": "viocrvqa_18999",
    "domain": "typography",
    "question": "...",
    "answer": "...",
    "evidence_images": ["viocrvqa_18999"]
  }
  ```
- **Xếp hạng thống nhất (`artifacts_cache/rankings_{pipeline}_{level}.jsonl`):** Quy chuẩn P1–P4 về cấp độ ảnh (`image_id`, `score`, `rank`). Với P1/P2 (chunk-based), lấy max-pooling điểm các chunk thuộc ảnh đó.
- **Tối ưu T4 16GB:** `ColQwen2` chạy 4-bit (`bitsandbytes`, `nf4`, `float16`), batch size 2–4, lưu cache OCR text / Markdown / embeddings ra đĩa ngay sau từng mức nhiễu.

---

## 3. Lộ trình Thực thi Chi tiết (4 Tuần — 28 Ngày)

### Tuần 1: Dữ liệu Công bố, Lọc Benchmark & Sinh Nhiễu (Ngày 1 – 7)

| Ngày | Công việc cụ thể | Đầu ra (Milestone) | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Ngày 1–2** | Dựng repo `ViScanRAG`, tải 3 paper gốc (`ViOCRVQA`, `Vintern-1B`, `ViTextVQA`) và các dataset công bố (`MC-OCR 2021`, `ViOCRVQA`, `ViTextVQA`, `ViInfographicVQA-test`, `ViDoRe DocVQA`). | Đủ paper + dataset công bố trong `data/external/`. | [x] |
| **Ngày 3–4** | Chạy `src/data/build_public_benchmark.py`: trích tập con cố định (`seed=42`) từ tập `test` của từng dataset công bố, lọc **150–225 Retrievable QA** (chia đều 3 miền) + trích tập **MC-OCR 2021** (ảnh thật) + **ViDoRe DocVQA** (control EN). | `data/pages/clean/` + `data/annotations/benchmark_qa.jsonl` + `benchmark_corpus.csv`. | [ ] |
| **Ngày 5–6** | Chạy `src/data/degrade.py` (`Augraphy` + `OpenCV`, `seed=42`) tạo **Mild** (135 DPI, ±3°, JPEG 60%) và **Severe** (80 DPI, Gaussian blur, ±7°, noise + shadow) cho toàn bộ kho ảnh `clean/`. | Đủ 3 bộ ảnh `clean/`, `mild/`, `severe/` + lưới ảnh kiểm tra trực quan. | [ ] |
| **Ngày 7** | Rà soát nhanh 100% câu hỏi đã lọc trong `benchmark_qa.jsonl` để chắc chắn không có câu hỏi mơ hồ / trùng lặp ảnh. | Chốt khóa bộ benchmark (`benchmark_qa.jsonl` v1.0). | [ ] |

### Tuần 2: Chạy Baseline P1, P2 & Bắt đầu P3 trên T4 16GB (Ngày 8 – 14)

| Ngày | Công việc cụ thể | Đầu ra (Milestone) | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Ngày 8–10** | **P1 (`PaddleOCR + BGE-M3`):** Chạy PaddleOCR (`lang='vi'`) trên `Clean / Mild / Severe` + `MC-OCR`, đo `DER` (lỗi dấu tiếng Việt giữa Clean và Mild/Severe), encode bằng `BGE-M3`, tính `Recall@1/5, NDCG@5` và `indexing_time`. | Cache OCR P1 + `rankings_p1_*.jsonl` + bảng Retrieval P1. | [ ] |
| **Ngày 11–12** | **P2 (`Docling + BGE-M3`):** Chạy `Docling` (chế độ `InputFormat.IMAGE` xuất Markdown) trên 3 mức + `MC-OCR`, encode `BGE-M3`, xuất Page-level Retrieval & latency. | Cache Markdown P2 + `rankings_p2_*.jsonl` + bảng Retrieval P2. | [ ] |
| **Ngày 13–14** | **P3 (`ColQwen2` 4-bit trên T4):** Cài `colpali-engine` + `vidore/colqwen2-v1.0` (4-bit), encode toàn bộ ảnh `Clean / Mild / Severe` + `MC-OCR`, lưu embeddings ra đĩa, ghi log VRAM & indexing time. | Embeddings P3 đã cache xong cho tất cả tập ảnh. | [ ] |

### Tuần 3: Hoàn tất P3, P4 (Hybrid RRF), Generator & Control EN (Ngày 15 – 21)

| Ngày | Công việc cụ thể | Đầu ra (Milestone) | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Ngày 15** | Truy vấn MaxSim cho **P3** trên toàn bộ câu hỏi × 3 mức + `MC-OCR`, ghi log `query_latency (ms)` và tính `Recall@1/5, NDCG@5`. | `rankings_p3_*.jsonl` + bảng đối chiếu RQ1 & RQ2. | [ ] |
| **Ngày 16–17** | **P4 (`Hybrid RRF`):** Chạy `src/pipelines/p4_hybrid_rrf.py` kết hợp `P2 + P3` (`k=60`) và chạy **Ablation trọng số** $w \in \{0.2, 0.3, 0.4, 0.5, 0.6, 0.7\}$ (kèm so sánh `P1 + P3`). | `rankings_p4_*.jsonl` + bảng Ablation trọng số RRF. | [ ] |
| **Ngày 18–20** | **End-to-End QA (`Gemini 2.5 Flash`):** Chạy Generator cố định cho P1–P4 trên 3 mức nhiễu + `MC-OCR`, chấm `ANLS` + `LLM-as-a-Judge (1–5)` + chấm tay 30 mẫu kiểm tra đồng thuận. Tách kết quả theo từng dataset/miền (RQ3). | `results/main_results.csv` & `results/ablation_by_domain.csv`. | [ ] |
| **Ngày 21** | **English Control (`ViDoRe DocVQA`):** Chạy P1–P4 trên 100 mẫu tiếng Anh ở mức `Clean` vs. `Severe` để so sánh độ dốc suy giảm giữa tiếng Việt và tiếng Anh. | `results/en_vs_vi_control.csv`. | [ ] |

### Tuần 4: Error Analysis, Vẽ Biểu đồ & Viết Bài báo (Ngày 22 – 28)

| Ngày | Công việc cụ thể | Đầu ra (Milestone) | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Ngày 22–23** | Trích **30 ca sai điển hình** phân loại lỗi tiếng Việt (mất dấu `DER`, vỡ bố cục/biểu đồ, nhiễu nền, lỗi Generator). Vẽ **Figure 1(a)** (Degradation Curve VI vs. EN), **Figure 1(b)** (Kiến trúc 4 Pipeline + Hybrid RRF), biểu đồ theo miền và bảng Latency/Cost. | `results/figures/` (300 DPI) + bảng Error Taxonomy. | [ ] |
| **Ngày 24–26** | Viết bản thảo LaTeX **8–10 trang** chuẩn TAIMMA 2027 (trích dẫn đầy đủ: *ColPali*, *VisRAG*, *Docling*, *Augraphy*, *ViOCRVQA*, *ViTextVQA*, *ViInfographicVQA*, *Vintern-1B / MC-OCR*). | `paper/main.pdf` hoàn chỉnh 8–10 trang. | [ ] |
| **Ngày 27–28** | Đối chiếu 100% số liệu, rà soát tiếng Anh học thuật & template CFP, làm sạch repo GitHub (chỉ đẩy code, script lọc tập con, danh sách ID và script sinh nhiễu — tuân thủ bản quyền dataset gốc). | Bản PDF sẵn sàng nộp + GitHub reproducibility package. | [ ] |

---

## 4. Checklist Chống Phản biện Bắt lỗi

- [ ] **100% Published & Reproducible:** Chỉ dùng tập `test` của các bộ dữ liệu đã công bố, công bố đúng danh sách `image_id` / `qid` + `seed=42` để ai cũng tái lập được 100%.
- [ ] **Chống lộ dữ liệu / Mơ hồ truy vấn:** Ghi rõ quy trình lọc Retrievable Queries (không chỉnh sửa đáp án gốc).
- [ ] **So sánh công bằng:** Retrieval tính đồng nhất ở cấp độ ảnh (`Recall@1/5, NDCG@5`), cố định 1 Generator (`Gemini 2.5 Flash`).
- [ ] **Bằng chứng tiếng Việt rõ ràng:** Có số liệu `DER` (lỗi dấu tiếng Việt), so sánh độ dốc tụt hiệu năng **Tiếng Việt vs. Tiếng Anh (`ViDoRe`)**, và kiểm chứng ảnh chụp thật (`MC-OCR 2021`).

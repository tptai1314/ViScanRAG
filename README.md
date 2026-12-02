# ViScanRAG

**ViScanRAG: Evaluating OCR-Based and OCR-Free Multimodal RAG on Degraded Vietnamese Documents**  
*(Mục tiêu: TAIMMA 2027 | Multimodal RAG & Document AI)*

## Giới thiệu Dự án

Các benchmark Multimodal RAG phổ biến hiện nay (như **ViDoRe**, **DocVQA**) chủ yếu đánh giá trên tài liệu **tiếng Anh sạch** (born-digital PDF), khiến nhiều người mặc định rằng truy xuất trực tiếp bằng ảnh (OCR-free như ColPali/ColQwen2) luôn vượt trội hơn OCR-based.

**ViScanRAG** là bộ thực nghiệm và nghiên cứu đánh giá độ bền của các kiến trúc Multimodal RAG trên **tài liệu PDF tiếng Việt** (với đặc thù hệ thống dấu thanh phức tạp, bảng biểu hành chính và báo cáo tài chính) dưới **3 mức độ suy giảm bản scan có kiểm soát**, đồng thời đề xuất cơ chế **Hybrid Fusion (RRF)** tối ưu giữa độ chính xác, độ trễ và chi phí.

### Câu hỏi nghiên cứu (Research Questions)
- **RQ1 (Hiệu năng gốc):** Trên tài liệu tiếng Việt sạch, OCR-free (`ColQwen2`) có vượt trội hơn OCR-based (`PaddleOCR` / `Docling` + `BGE-M3`) không?
- **RQ2 (Độ bền dưới nhiễu scan):** Khi chất lượng ảnh giảm từ `Clean` → `Mild` → `Severe`, kiến trúc nào giữ hiệu năng tốt hơn và khoảng cách giữa chúng thay đổi ra sao?
- **RQ3 (Đặc thù nội dung & tiếng Việt):** Mỗi kiến trúc mạnh/yếu ở loại nội dung nào (*văn bản thuần, bảng biểu, biểu đồ*), và tỷ lệ lỗi do **mất dấu tiếng Việt** (`DER`) chiếm bao nhiêu?

---

## Tổng quan Thực nghiệm

| Hạng mục | Thiết lập |
| :--- | :--- |
| **Dữ liệu** | 45–50 PDF tiếng Việt (~350 trang: Báo cáo tài chính, Văn bản pháp luật, Giáo trình) + **150 câu hỏi QA** duyệt tay (50 Text, 50 Table, 50 Chart/Layout) + 10–15 trang chụp điện thoại thật (Sanity check). |
| **Mô hình nhiễu scan** | **Clean** (200–300 DPI) → **Mild** (120–150 DPI, ±3°, JPEG 60%) → **Severe** (72–90 DPI, Gaussian blur, ±7°, noise + shadow qua `Augraphy`/`OpenCV`). |
| **4 Pipelines** | **P1:** `PaddleOCR + BGE-M3` · **P2:** `Docling (Markdown) + BGE-M3` · **P3:** `ColQwen2` (OCR-free, 4-bit) · **P4 (Đề xuất):** `Hybrid RRF (P2 + P3)`. |
| **Generator cố định** | `Gemini 2.5 Flash` (hoặc `Qwen2.5-VL-7B`) dùng thống nhất cho P1–P4. |
| **Chỉ số đánh giá** | **Retrieval (Page-level):** `Recall@1`, `Recall@5`, `NDCG@5` · **QA:** `ANLS`, `LLM-as-a-Judge (1–5)`, `DER` (lỗi dấu tiếng Việt) · **System:** Indexing time, Query latency, VRAM/Cost. |

> Xem kế hoạch triển khai chi tiết 4 tuần tại [PLAN.md](PLAN.md).

---

## Cấu trúc Thư mục

```text
ViScanRAG/
├── configs/
│   └── experiment.yaml          # Cấu hình 3 mức nhiễu, model IDs, tham số RRF & QA
├── data/
│   ├── raw_pdfs/                # PDF gốc chia theo miền (finance/, legal/, textbook/)
│   ├── real_phone_scans/        # 10-15 trang chụp điện thoại thật (Sim-to-Real)
│   ├── pages/                   # Ảnh trang đã render: clean/, mild/, severe/
│   └── annotations/             # docs_manifest.csv & qa_150.jsonl
├── src/
│   ├── data/                    # pdf_to_images.py, degrade.py, qa_helper.py
│   ├── pipelines/               # P1, P2, P3, P4 (p4_hybrid_rrf.py)
│   ├── generation/              # Wrapper gọi Gemini 2.5 Flash API
│   └── eval/                    # retrieval_metrics.py, qa_metrics.py (ANLS, DER), plotting
├── notebooks/                   # Notebook chạy GPU T4 16GB (Colab / Kaggle)
├── artifacts_cache/             # Cache OCR text, embeddings, retrieval rankings
├── results/                     # Bảng CSV tổng hợp, error analysis, hình vẽ bài báo
├── paper/                       # Mã nguồn LaTeX bản thảo TAIMMA 2027 (8-10 trang)
└── PLAN.md                      # Kế hoạch nghiên cứu & thực thi chi tiết 4 tuần
```

---

## Hướng dẫn Chạy nhanh (Quick Start)

1. **Cài đặt thư viện:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Đặt PDF tiếng Việt** vào `data/raw_pdfs/finance/`, `data/raw_pdfs/legal/`, `data/raw_pdfs/textbook/`.
3. **Render ảnh Clean (200 DPI) và xuất manifest:**
   ```bash
   python -m src.data.pdf_to_images --config configs/experiment.yaml
   ```
4. **Tạo bộ ảnh nhiễu Mild & Severe (cố định seed `42`):**
   ```bash
   python -m src.data.degrade --config configs/experiment.yaml
   ```
5. **Sinh câu hỏi QA ứng viên để duyệt tay** (cần biến môi trường `GEMINI_API_KEY`):
   ```bash
   python -m src.data.qa_helper --config configs/experiment.yaml --num-per-doc 4
   ```

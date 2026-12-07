# ViScanRAG

**ViScanRAG: Evaluating OCR-Based and OCR-Free Multimodal RAG on Degraded Vietnamese Documents**  
*(Mục tiêu: TAIMMA 2027 | Multimodal RAG & Document AI)*

## Giới thiệu Dự án

Các benchmark Multimodal RAG hàng đầu hiện nay (như **ViDoRe**, **DocVQA**) chủ yếu đánh giá trên tài liệu **tiếng Anh sạch**, khiến cộng đồng mặc định rằng truy xuất trực tiếp bằng ảnh (OCR-free như ColPali/ColQwen2) luôn vượt trội hơn OCR-based.

**ViScanRAG** là khung thực nghiệm sử dụng **100% các bộ dữ liệu học thuật đã công bố bài báo** để đánh giá độ bền của các kiến trúc Multimodal RAG trên **tài liệu & ảnh chứa chữ tiếng Việt** (đặc thù dấu thanh, nhiều font chữ, biểu đồ/infographic và chữ trên nền tự nhiên) dưới **3 mức độ suy giảm bản scan có kiểm soát (`Clean → Mild → Severe`)**, đồng thời đề xuất cơ chế **Hybrid Fusion (RRF)** tối ưu giữa độ chính xác, độ trễ và chi phí.

### Câu hỏi nghiên cứu (Research Questions)
- **RQ1 (Hiệu năng gốc):** Trên ảnh tài liệu tiếng Việt sạch, OCR-free (`ColQwen2`) có vượt trội hơn OCR-based (`PaddleOCR` / `Docling` + `BGE-M3`) không?
- **RQ2 (Độ bền dưới nhiễu scan):** Khi chất lượng ảnh giảm từ `Clean` → `Mild` → `Severe`, kiến trúc nào giữ phong độ tốt hơn và khoảng cách hiệu năng thay đổi ra sao (kèm đối chứng với tiếng Anh `ViDoRe`)?
- **RQ3 (Đặc thù nội dung & tiếng Việt):** Mỗi kiến trúc mạnh/yếu ở miền nào (*Văn bản in/font — ViOCRVQA*, *Biểu đồ/Bố cục — ViInfographicVQA*, *Scene text — ViTextVQA*), và tỷ lệ lỗi do **mất dấu tiếng Việt (`DER`)** chiếm bao nhiêu?

---

## Bộ dữ liệu 100% Công bố (Peer-Reviewed Published Benchmarks)

| Vai trò | Dataset & Bài báo công bố | Nguồn chính thức của tác giả | Quy mô dùng trong ViScanRAG |
| :--- | :--- | :--- | :--- |
| **Miền 1: Văn bản & Font in ấn** | **ViOCRVQA** *(Multimedia Systems, Springer 2025 — UIT, `DOI: 10.1007/s00530-025-01696-7`)* | `qhnhynmm/ViOCRVQA-Dataset` / `huyhuy123/ViOCRVQA` | 150 ảnh `test` + 60 QA gốc (`Clean → Mild → Severe`) |
| **Miền 2: Biểu đồ, Bảng & Bố cục** | **ViInfographicVQA** *(AAAIW 2026 — AI VIETNAM Lab & NEU, `arXiv:2512.12424`)* | `duytranus/ViInfographicVQA` / `duongtruongbinh/ViInfographicVQA` | 150 ảnh `test` + 60 QA gốc (`Clean → Mild → Severe`) |
| **Miền 3: Chữ nền phức tạp** | **ViTextVQA** *(Expert Systems with Applications, Elsevier 2025 — UIT, `DOI: 10.1016/j.eswa.2025.130839`)* | `minhquan6203/ViTextVQA` | 150 ảnh `test` + 60 QA gốc (`Clean → Mild → Severe`) |
| **Đối chứng tiếng Anh (Control)** | **ViDoRe DocVQA** *(ICLR 2025 / WACV 2021)* | `vidore/docvqa_test_subsampled` | 100 ảnh `test` + 100 QA gốc (`Clean → Severe`) |

*Tổng cộng: **550 ảnh corpus** và **280 câu hỏi QA** (`seed=42`), 100% từ tập `test` của các bộ dữ liệu có bài báo công bố chính thức.*

### 4 Pipelines Thực nghiệm
- **P1 (Traditional OCR):** `PaddleOCR (vi)` + `BGE-M3`
- **P2 (Layout-Aware OCR):** `Docling` (Image → Markdown) + `BGE-M3`
- **P3 (OCR-Free Visual Retrieval):** `ColQwen2` (4-bit trên T4 16GB)
- **P4 (Đề xuất — Hybrid):** Weighted Reciprocal Rank Fusion (`P2 + P3`)
- **Generator cố định:** `Gemini 2.5 Flash` (hoặc `Qwen2.5-VL-7B`)

> Xem kế hoạch triển khai chi tiết 4 tuần tại [PLAN.md](PLAN.md).

---

## Cấu trúc Thư mục

```text
ViScanRAG/
├── configs/
│   └── experiment.yaml            # Cấu hình tập con benchmark, 3 mức nhiễu, RRF & models
├── data/
│   ├── external/                  # Dataset gốc đã tải (ignored by git)
│   ├── pages/                     # Tập ảnh test đã trích & sinh nhiễu: clean/, mild/, severe/
│   └── annotations/               # benchmark_corpus.csv & benchmark_qa.jsonl
├── src/
│   ├── data/                      # download_external.py, build_public_benchmark.py, degrade.py
│   ├── pipelines/                 # P1, P2, P3, P4 (p4_hybrid_rrf.py)
│   ├── generation/                # Wrapper gọi Gemini 2.5 Flash API
│   └── eval/                      # retrieval_metrics.py, qa_metrics.py (ANLS, DER), plotting
├── notebooks/                     # Notebook tối ưu chạy GPU T4 16GB (Colab / Kaggle)
├── artifacts_cache/               # Cache OCR text, embeddings, retrieval rankings
├── results/                       # Bảng CSV tổng hợp, error analysis, hình vẽ bài báo
├── paper/                         # Mã nguồn LaTeX bản thảo TAIMMA 2027 (8-10 trang)
└── PLAN.md                        # Kế hoạch thực thi chi tiết 4 tuần
```

---

## Hướng dẫn Chạy nhanh (Quick Start)

1. **Cài đặt thư viện:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Tạo tập benchmark chuẩn hóa (từ các dataset công bố trong `data/external/`):**
   ```bash
   python -m src.data.build_public_benchmark --config configs/experiment.yaml
   ```
3. **Sinh 2 mức nhiễu Mild & Severe (cố định seed `42`):**
   ```bash
   python -m src.data.degrade --config configs/experiment.yaml
   ```

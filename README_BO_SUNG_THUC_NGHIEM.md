# Hướng dẫn Chạy Bổ sung Thực nghiệm ViScanRAG (Trên Máy GPU Chính RTX 5070 Ti 12 GB)

File này tổng hợp toàn bộ các thực nghiệm bổ sung nhằm khóa chặt các giới hạn đã nêu trong bài báo **ViScanRAG (TAIMMA 2027, Springer LNCS)**, được sắp xếp theo thứ tự **từ ƯU TIÊN THẤP ĐẾN ƯU TIÊN CAO** (nếu gấp thời gian, hãy đi từ dưới lên: làm **Mức 4 trước**, rồi đến **Mức 3**, **Mức 2**, cuối cùng mới cân nhắc **Mức 1**).

---

## Chuẩn bị trước khi chạy (bắt buộc)

1. Cập nhật code mới nhất (đặc biệt là file `src/eval/analyze_results.py` đã bổ sung kiểm định ghép cặp cho `combsum_zscore` / `F-Z`):
   ```powershell
   git pull
   ```
   *(Hoặc chép đè file `src/eval/analyze_results.py` mới nhất từ bản gửi kèm.)*
2. Kiểm tra trên máy chính vẫn còn 2 thư mục `artifacts_cache\` và `data\pages\clean\`:
   ```powershell
   Test-Path artifacts_cache\rankings_combsum_zscore_clean.jsonl
   Test-Path data\pages\clean
   ```
   Cả hai đều trả về `True` là có thể chạy ngay.

---

## Bảng tóm tắt lộ trình (Ưu tiên từ Thấp → Cao)

| Thứ tự | Mức ưu tiên | Hạng mục bổ sung | Thời gian ước lượng (RTX 5070 Ti 12 GB) | Mục tiêu khoa học |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **Thấp** | Mở rộng quy mô 500 ảnh / 200 QA, cân bằng kho EN 192 ảnh, bỏ dấu 2 phía, chấm tay 100 câu ViOCRVQA | ~6–10 giờ GPU + sửa toàn bộ bảng/hình | Giảm bề rộng 95% CI, đối chứng chặt hơn *(chỉ làm nếu còn nhiều thời gian)* |
| **2** | **Trung bình** | Thêm tập ảnh chụp điện thoại thật **MC-OCR 2021** (100 hóa đơn thật) | ~15–20 phút GPU *(+ ~15 phút tải data)* | Bằng chứng **Sim-to-Real** (không chỉ phụ thuộc nhiễu giả lập OpenCV) |
| **3** | **Cao** | Chạy **đa seed nhiễu (`102, 202`)** cho `Mild` và `Severe` | **~30 phút** (chỉ `P3`) / **~3.5 giờ** (`P3 + P2b`) | Báo cáo `mean ± std`, kiểm chứng độ ổn định của `P3` ở mức `Mild` |
| **4** | **Cao nhất (Làm trước)** | Chạy kiểm định thống kê **Holm-Bonferroni cho `F-Z vs. P3`** | **~1–2 phút CPU** *(không cần GPU)* | Khóa chặt kết luận `F-Z` vượt `P3` ở Abstract, Section 5.3 và Conclusion |

---

## MỨC 1 — ƯU TIÊN THẤP *(Tùy chọn, chỉ làm nếu còn nhiều thời gian trước hạn nộp)*

> **Lưu ý:** Phần này tốn nhiều thời gian nhất và nếu thay đổi quy mô dataset sẽ phải cập nhật lại toàn bộ bảng biểu + hình vẽ trong bài báo. Chỉ thực hiện sau khi đã xong Mức 4, Mức 3 và Mức 2.

### 1.1. Chấm rà soát thủ công 100 truy vấn ViOCRVQA *(không cần GPU, ~30–45 phút)*
- Mở file `data/annotations/viocrvqa_manual_audit_100.csv`.
- Kiểm tra thủ công 100 câu hỏi đã khử ngữ cảnh để ghi nhận tỷ lệ *unique gold page* (không nhập nhằng giữa các cuốn sách) và `0%` lộ đáp án, giúp bỏ lưu ý *"unannotated 100-query sheet"* ở Section 3.2 và Limitations.

### 1.2. Đối chứng bỏ dấu đồng thời 2 phía *(cả câu hỏi lẫn tài liệu, ~10 phút GPU)*
- Hiện bài mới chạy bỏ dấu 1 phía tài liệu (`Clean-NoDiacritics`, câu hỏi giữ nguyên dấu).
- Có thể chạy thêm 1 nhánh đối chứng bỏ dấu đồng thời cả `question` và `document` trên `P2b` Clean để tách riêng:
  - Phần tụt điểm do **mất thông tin từ vựng** (đồng âm khác nghĩa tiếng Việt), và
  - Phần tụt điểm do **lệch chính tả giữa truy vấn có dấu và văn bản mất dấu**.

### 1.3. Mở rộng quy mô lên 500 ảnh / 200 QA mỗi miền & cân bằng kho EN–VI *(~6–10 giờ GPU)*
- Chỉ làm nếu muốn nộp phiên bản mở rộng (journal / bản sửa lớn):
  - Sửa `max_images: 500`, `max_queries: 200` trong `configs/experiment.yaml` (nâng Test tiếng Việt từ `315` lên `420` câu, thu hẹp độ rộng 95% CI từ ~8–9 điểm phần trăm xuống ~6–7 điểm).
  - Bổ sung kiểm tra phụ cắt kho `ViDoRe InfoVQA-EN` xuống đúng `192` ảnh (150 đích + 42 gây nhiễu) ngang bằng `ViInfographicVQA` để kiểm định `Language × Degradation` cùng kích thước kho tuyệt đối.

---

## MỨC 2 — ƯU TIÊN TRUNG BÌNH *(Sim-to-Real trên ảnh chụp điện thoại thật MC-OCR 2021)*

- **Thời gian chạy GPU:** ~15–20 phút (chỉ 100 ảnh, 1 mức ảnh thật, không cần sinh nhiễu).
- **Lợi ích:** Giải quyết trực tiếp điểm yếu *"chỉ dùng nhiễu tổng hợp OpenCV"* mà reviewer rất hay hỏi.

### Bước 1: Tải và đặt đúng vị trí dữ liệu gốc MC-OCR 2021 (RIVF 2021)
Tải bộ dữ liệu chính thức MC-OCR 2021 và đặt đúng 2 đường dẫn đã cấu hình sẵn trong `configs/experiment.yaml`:
- File CSV: `data/external/mcocr_2021_official/mcocr_train_df.csv`
- Thư mục ảnh: `data/external/mcocr_2021_official/mcocr_train_data/train_images/`

### Bước 2: Chạy lại build benchmark và các nhánh trên `clean` *(tận dụng cache cũ, chỉ chạy thêm 100 ảnh MC-OCR)*
```powershell
python -m src.data.build_public_benchmark --config configs/experiment.yaml
python -m src.pipelines.p1_paddleocr --config configs/experiment.yaml --levels clean --use-gpu --ocr-only
python -m src.pipelines.p1_paddleocr --config configs/experiment.yaml --levels clean --device cuda --batch-size 16
python -m src.pipelines.p2_docling --config configs/experiment.yaml --levels clean --device cuda --batch-size 16
python -m src.pipelines.p2b_vlm_ocr --config configs/experiment.yaml --levels clean --device cuda --batch-size 16
python -m src.pipelines.p3_colqwen2 --config configs/experiment.yaml --levels clean --batch-size 1 --query-batch-size 8
python -m src.pipelines.p4_hybrid_rrf --config configs/experiment.yaml --ocr-branch p2b --levels clean mild severe
python -m src.eval.analyze_results --config configs/experiment.yaml --levels clean mild severe --split test
```
> **Lưu ý an toàn:** Nên sao lưu thư mục `data/annotations/` và `results/` hiện tại sang một thư mục backup trước khi chạy `build_public_benchmark` để không ghi đè mất kết quả bản 1,092 ảnh đang ổn định.

### File cần gửi lại sau Mức 2
- `results/retrieval_summary.csv`
- `results/ablation_by_domain.csv`
- `results/fusion_comparison_test.csv`
- `results/metrics_with_ci95.csv` *(sẽ có thêm scope `mcocr_real`)*

---

## MỨC 3 — ƯU TIÊN CAO *(Đa seed nhiễu `42, 102, 202` để báo cáo `mean ± std`)*

- **Thời gian chạy:**
  - **Gói nhanh (khuyên dùng nếu gấp):** ~30 phút GPU (sinh ảnh 3 phút + chạy riêng `P3 ColQwen2.5` ~28 phút).
  - **Gói đầy đủ (nếu chạy qua đêm):** ~3.5 giờ (`P3 + P2b`) hoặc ~8.5 giờ (`P1 + P2b + P3`).
- **Lợi ích:** Xác nhận độ ổn định của kết quả qua 3 hạt giống độc lập, giải thích rõ xem mức nhích `+1.20 pp` của `P3` ở `Mild` có lặp lại qua nhiều seed hay không.

### Bước 1: Sinh ảnh nhiễu cho 2 seed bổ sung (`102`, `202`) *(~2–3 phút CPU)*
*(Không ghi đè `mild/` và `severe/` của seed 42; tự tạo thêm `mild_s102`, `severe_s102`, `mild_s202`, `severe_s202`.)*
```powershell
python -m src.data.degrade --config configs/experiment.yaml --seeds 42 102 202
```

### Bước 2A: Gói nhanh — chạy `P3 (ColQwen2.5)` trên 2 seed mới *(~28 phút GPU)*
```powershell
python -m src.pipelines.p3_colqwen2 --config configs/experiment.yaml --levels mild_s102 severe_s102 mild_s202 severe_s202 --batch-size 1 --query-batch-size 8
```

### Bước 2B: *(Tùy chọn nếu còn thời gian ~3.2 giờ GPU)* — chạy thêm `P2b (Qwen2.5-VL OCR)` để so trực tiếp `P3 vs. P2b` đa seed
```powershell
python -m src.pipelines.p2b_vlm_ocr --config configs/experiment.yaml --levels mild_s102 severe_s102 mild_s202 severe_s202 --device cuda --batch-size 16
```

### Bước 2C: *(Tùy chọn qua đêm)* — chạy thêm `P1 (PaddleOCR)` (~5 giờ)
```powershell
python scripts/run_package_b_12gb.py --stage extra-seeds
```

### Bước 3: Xuất bảng tổng hợp điểm đa seed
```powershell
python -m src.eval.analyze_results --config configs/experiment.yaml --levels clean mild severe mild_s102 severe_s102 mild_s202 severe_s202 --split test
```

### File cần gửi lại sau Mức 3
- `results/metrics_with_ci95.csv` *(chứa đủ kết quả `mild_s102`, `severe_s102`, `mild_s202`, `severe_s202`)*
- `results/significance_tests.csv`

---

## MỨC 4 — ƯU TIÊN CAO NHẤT *(BẮT BUỘC LÀM ĐẦU TIÊN — CHỈ MẤT 1–2 PHÚT CPU)*

- **Thời gian chạy:** ~1–2 phút (chỉ chạy CPU trên các file ranking đã cache sẵn trong `artifacts_cache/`, **không cần GPU**).
- **Lợi ích:** Bổ sung ngay kiểm định ghép cặp bootstrap + hiệu chỉnh **Holm-Bonferroni** cho **`F-Z (combsum_zscore) vs. P3`**, `F-Z vs. P2b`, `F-Z vs. RRF-Fixed`, và `F-Z vs. RRF-Adaptive` — khóa chặt luận điểm chính trong Abstract, Section 5.3 và Conclusion của bài báo.

### Lệnh chạy duy nhất
```powershell
python -m src.eval.analyze_results --config configs/experiment.yaml --levels clean mild severe --split test
```

### Kiểm tra nhanh kết quả vừa sinh
```powershell
Select-String -Path results\significance_tests.csv -Pattern "combsum_zscore"
```
Nếu hiện đủ các dòng `combsum_zscore,p3`, `combsum_zscore,p2b`, `combsum_zscore,p4`, `combsum_zscore,p4_adaptive` qua 3 mức `clean / mild / severe` là thành công 100%.

### File cần gửi lại ngay sau Mức 4
1. `results/significance_tests.csv`
2. *(Rất nên gửi kèm để dự phòng, nén zip lại chỉ ~2–5 MB)* Toàn bộ các file `artifacts_cache/rankings_*.jsonl`:
   ```powershell
   Compress-Archive -Path artifacts_cache\rankings_*.jsonl -DestinationPath rankings_backup.zip -Force
   ```

---

## Checklist gửi file lại để cập nhật bài báo (`main.tex` & `main_vi.tex`)

- [ ] `results/significance_tests.csv` *(từ Mức 4 — quan trọng nhất)*
- [ ] `rankings_backup.zip` *(chứa `artifacts_cache/rankings_*.jsonl` để sau này có thể chạy lại mọi thống kê trên máy khác trong 1 phút)*
- [ ] `results/metrics_with_ci95.csv` *(nếu đã chạy thêm Mức 3 đa seed hoặc Mức 2 MC-OCR 2021)*
- [ ] `results/retrieval_summary.csv`, `results/ablation_by_domain.csv`, `results/fusion_comparison_test.csv` *(nếu đã chạy Mức 2 MC-OCR 2021)*

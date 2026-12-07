# ĐỀ XUẤT CHI TIẾT ĐỀ TÀI NGHIÊN CỨU KHOA HỌC: ViScanRAG (Phiên bản v2.0)

**Kính gửi Thầy/Cô,**  
Em xin gửi bản đề xuất chi tiết phiên bản **v2.0** (đã rà soát và khắc phục các rủi ro về tính hợp lệ thống kê, nhiễu miền đối chứng EN vs. VI, quy mô mẫu, rò rỉ siêu tham số, độ mạnh baseline OCR/OCR-free và thiên vị đánh giá) của đề tài **ViScanRAG**, định vị là một nghiên cứu **Benchmark & Phân tích Thực nghiệm** hướng tới hội nghị quốc tế **TAIMMA 2027**.

---

## 1. Thông tin chung về Đề tài

- **Tên đề tài (Tiếng Anh):** *ViScanRAG: Evaluating OCR-Based and OCR-Free Multimodal RAG on Degraded Vietnamese Visual-Text Images*
- **Tên đề tài (Tiếng Việt):** *ViScanRAG: Đánh giá Thực nghiệm các Kiến trúc Multimodal RAG có OCR và không OCR trên Ảnh Chứa Chữ Tiếng Việt Dưới Điều kiện Suy giảm Chất lượng*
- **Định vị đóng góp:** **Benchmark + Phân tích thực nghiệm có kiểm soát** (Hybrid Fusion là đóng góp thực nghiệm bổ trợ, không phóng đại tính mới thuật toán).
- **Mục tiêu công bố:** Hội nghị quốc tế **TAIMMA 2027** (*16–18/03/2027, Kyoto, Nhật Bản*; 8–10 trang, kỷ yếu dự kiến **Springer CCIS** — cần xác minh chính thức CFP, hạn nộp và quy định double-blind tại `taimma-conf.org`; sẽ sử dụng repo ẩn danh khi nộp bản thảo review).
- **Kho mã nguồn phát triển:** `https://github.com/tptai1314/ViScanRAG`
- **Hạ tầng thực nghiệm:** 1 × GPU NVIDIA T4 16GB (Google Colab / Kaggle, sử dụng `float16`) + `Gemini 2.5 Flash API` + mô hình mã nguồn mở `Qwen2.5-VL-3B-Instruct`.

---

## 2. Động lực & Khoảng trống Nghiên cứu (Research Gaps)

Các hệ thống truy xuất đa phương thức không cần OCR (*OCR-free Visual Retrieval* như **ColPali** / **ColQwen2.5** và **VisRAG** — ICLR 2025) cùng các nghiên cứu đánh giá lỗi OCR trong RAG như **OHRBench** (*ICCV 2025*) và **ViDoRe v2** (*2025*) đã mở ra góc nhìn mới về đánh đổi giữa OCR và truy xuất thị giác trực tiếp. Tuy nhiên, trong bối cảnh **tiếng Việt**, vẫn tồn tại **3 khoảng trống thực nghiệm cần kiểm chứng định lượng**:

1. **Từ Single-Image VQA sang Multi-Document Multimodal RAG cho tiếng Việt:**  
   Các benchmark tiếng Việt đã công bố (*ViOCRVQA* — Multimedia Systems 2025, *ViTextVQA* — ESWA 2025, *ViInfographicVQA* — AAAIW 2026) và mô hình VLM tiếng Việt (*Vintern-1B*, 2024) chủ yếu đánh giá bài toán **Single-Image VQA** (đã biết trước ảnh chứa đáp án). Hiệu năng truy xuất trên kho hàng trăm đến hàng nghìn ảnh chứa chữ tiếng Việt vẫn chưa được đo lường có hệ thống.
2. **Thiếu bằng chứng kiểm soát về tương tác *Ngôn ngữ × Suy giảm chất lượng ảnh* và tác động nhân quả của dấu thanh tiếng Việt:**  
   Ảnh chụp/số hóa thực tế thường gặp suy giảm độ phân giải, nghiêng, mờ nét, nén JPEG và bóng đổ ánh sáng. Khác với tiếng Anh, tiếng Việt có hệ thống dấu thanh/dấu mũ chồng tầng mang nghĩa từ vựng. Cần một thiết kế **đối chứng cùng miền nội dung** (Infographic tiếng Việt vs. Infographic tiếng Anh) cùng thí nghiệm **tước dấu trực tiếp (`Clean-NoDiacritics`)** để tách bạch ảnh hưởng của dấu thanh khỏi loại nội dung và độ yếu của bộ OCR.
3. **Thiếu đối chiếu công bằng giữa OCR cổ điển, VLM-OCR hiện đại, OCR-free thế hệ mới và các phương pháp Fusion trên cả ảnh nhiễu tổng hợp lẫn ảnh chụp thật:**  
   Các đánh giá trước thường chỉ so OCR cổ điển yếu với OCR-free mới. Cần đối chiếu toàn diện giữa **BM25 (lexical)**, **PaddleOCR**, **Docling (RapidOCR + layout)**, **VLM-OCR (`Qwen2.5-VL`)**, **cận trên GT-OCR**, **OCR-free thế hệ mới (`ColQwen2.5-v0.2`)** và các chiến lược **Fusion** (`CombSUM`, `Z-Score`, `Weighted RRF`, `Oracle-by-Level`, `Quality-Aware Adaptive RRF`) — có kiểm chứng trên tập phụ **ảnh chụp điện thoại thật**.

---

## 3. Câu hỏi Nghiên cứu (Research Questions — Tinh gọn)

- **RQ1 (Hiệu năng gốc & Đặc thù miền):** Trên 3 miền ảnh chứa chữ tiếng Việt sạch (*bìa sách/font*, *infographic*, *scene text*), OCR-free thế hệ mới (`ColQwen2.5-v0.2`) đạt hiệu năng ra sao so với các nhánh OCR từ cổ điển (`PaddleOCR`, `Docling/RapidOCR`, `BM25`) đến hiện đại (`Qwen2.5-VL OCR`) và cận trên `GT-OCR`?
- **RQ2 (Độ bền dưới suy giảm ảnh & Vai trò nhân quả của dấu thanh):** Khi chất lượng ảnh suy giảm qua `Clean → Mild → Severe` (3 seed nhiễu độc lập), tương tác **Ngôn ngữ × Mức nhiễu** giữa **Infographic tiếng Việt (`ViInfographicVQA`)** và **Infographic tiếng Anh (`ViDoRe InfoVQA`, đồng bộ 500 ảnh / 200 QA / đủ 3 mức)** khác biệt thế nào, và **thí nghiệm tước dấu (`Clean-NoDiacritics`)** cho thấy việc mất dấu gây tụt bao nhiêu điểm `NDCG@5`?
- **RQ3 (Hiệu quả Fusion không cần huấn luyện & Kiểm chứng ảnh chụp thật):** Khi điều chỉnh siêu tham số hoàn toàn trên tập `Dev (30%)` và đánh giá độc lập trên `Test (70%)`, các cơ chế Fusion (`CombSUM`, `Z-Score`, `Weighted RRF`, `Quality-Aware Adaptive RRF`) có cải thiện có ý nghĩa thống kê (paired bootstrap + **Holm–Bonferroni** + **95% CI**) so với từng nhánh đơn lẻ trên cả dữ liệu suy giảm tổng hợp lẫn tập phụ **ảnh chụp thật (`MC-OCR 2021`)** hay không?

---

## 4. Thiết kế Bộ dữ liệu v2.0 (100% Dataset có Bài báo Công bố, Khử nhiễu miền & Tăng sức mạnh thống kê)

Để khắc phục hiệu ứng trần (*ceiling effect*) ở corpus nhỏ và loại bỏ nhiễu miền trong so sánh VI vs. EN, thiết kế v2.0 nâng quy mô lên **500 ảnh corpus + 200 QA mỗi miền** (chỉ dùng tập `test` của các bộ dữ liệu đã công bố bài báo phản biện, cố định `seed=42`) và bổ sung đối chứng **cùng miền Infographic EN vs. VI** cùng tập phụ **ảnh chụp thật**:

| Dataset & Bài báo công bố chính thức | Vai trò / Miền nội dung | Corpus ảnh (`test`) | Truy vấn QA (`Dev 30% / Test 70%`) | Chế độ chất lượng ảnh |
| :--- | :--- | :---: | :---: | :--- |
| **ViOCRVQA** *(Multimedia Systems, Springer 2025 — UIT; DOI `10.1007/s00530-025-01696-7`)* | Văn bản in & đa dạng font (bìa sách VI) | **500** | **200** *(60 Dev / 140 Test)* | `Clean → Mild → Severe` *(3 seeds)* |
| **ViInfographicVQA** *(AAAIW 2026 — AI VIETNAM Lab & NEU; `arXiv:2512.12424`)* | Biểu đồ, bảng biểu & bố cục phức tạp (VI) | **500** | **200** *(60 Dev / 140 Test)* | `Clean → Mild → Severe` *(3 seeds)* |
| **ViTextVQA** *(Expert Systems with Applications, Elsevier 2025 — UIT; DOI `10.1016/j.eswa.2025.130839`)* | Chữ tiếng Việt trên nền tự nhiên (*Scene text*) | **500** | **200** *(60 Dev / 140 Test)* | `Clean → Mild → Severe` *(3 seeds)* |
| **ViDoRe InfoVQA** *(WACV 2022 InfographicVQA / ICLR 2025 ViDoRe; `vidore/infovqa_test_subsampled`)* | **Đối chứng cùng miền Infographic tiếng Anh (Control EN vs. VI)** | **500** | **200** *(60 Dev / 140 Test)* | `Clean → Mild → Severe` *(3 seeds)* |
| **MC-OCR 2021** *(IEEE-RIVF 2021; DOI `10.1109/RIVF51545.2021.9642077`, bản gốc RIVF 2021)* | **Tập phụ ảnh chụp điện thoại thật (Sim-to-Real Validation)** | **~100** | **~100** *(trích 4 trường chuẩn)* | Giữ nguyên ảnh chụp thật (không giả lập) |
| **Tổng cộng** | **5 bộ dữ liệu có bài báo phản biện** | **2.100** | **900** | |

### 4.1. Kiểm soát Tính hợp lệ Dữ liệu (Chống rò rỉ & Nhập nhằng)
- **Chia tách `Dev (30%) / Test (70%)` cố định theo `seed=42`:** Mọi siêu tham số của Fusion (`w` trong Weighted RRF, `w_min/w_max` trong Adaptive RRF, trọng số Oracle theo mức) **chỉ được chọn trên `Dev`**; toàn bộ bảng kết quả chính và kiểm định thống kê báo cáo độc lập trên **`Test`**.
- **Kiểm soát Query De-contextualization cho `ViOCRVQA`:**
  - Ghép chính `Title` ground-truth của ảnh vào câu hỏi về tác giả/NXB/dịch giả, lọc loại hoàn toàn các bìa trùng tiêu đề hoặc cùng sê-ri dễ gây nhập nhằng giữa 500 bìa sách, kiểm chứng thủ công 100 truy vấn để chắc chắn mỗi câu có đúng 1 ảnh đáp án duy nhất và `0` ca lộ đáp án.
  - Vì việc chèn tiêu đề tạo lợi thế so khớp từ khóa cho OCR ở ảnh sạch, kết quả **RQ1** sẽ **báo cáo và diễn giải tách biệt** `ViOCRVQA` (de-contextualized) với `ViInfographicVQA` & `ViTextVQA` (100% câu hỏi gốc).
- **Biện minh mô hình suy giảm ảnh (`Image/Capture Degradation`):** Thay vì gọi là "scan" trên ảnh scene text, quy trình được định nghĩa thống nhất là **suy giảm chất lượng ảnh chụp/số hóa** (hạ phân giải, nghiêng góc chụp, mờ Gaussian, bóng đổ ánh sáng, nhiễu cảm biến, nén JPEG) — phản ánh đúng cả tài liệu scan cũ lẫn ảnh chụp điện thoại xa/rung tay. Chạy **3 seed nhiễu độc lập** (`seed ∈ {42, 102, 202}`) để báo trung bình ± độ lệch chuẩn, kèm đo **OCR CER** ở từng mức nhằm hiệu chuẩn khách quan độ khó `Mild` và `Severe`.
- **Đối chứng công bằng EN vs. VI:** Tập trung so sánh **cùng miền 1-đối-1** giữa **`ViInfographicVQA (VI, 500 ảnh, 200 QA)`** và **`ViDoRe InfoVQA (EN, 500 ảnh, 200 QA)`** trên đủ cả 3 mức `Clean / Mild / Severe`, kèm kiểm định tương tác `Ngôn ngữ × Mức nhiễu`.

---

## 5. Phương pháp, Kiến trúc So sánh & Đánh giá Chặt chẽ

### 5.1. Hệ thống Baseline & Các Nhánh Truy xuất (Tách biệt OCR, Layout, Lexical và Visual)

| Mã | Kiến trúc | Mục đích khoa học |
| :--- | :--- | :--- |
| **B0** | **BM25 (tách từ tiếng Việt)** trên text OCR | Mốc truy xuất từ khóa (*lexical baseline*) để tách hiệu ứng embedding đa ngôn ngữ. |
| **UB** | **Cận trên GT-OCR** + `BGE-M3` *(trên tập có sẵn GT text)* | Tách biệt hoàn toàn **lỗi OCR** khỏi **lỗi mô hình truy xuất (`BGE-M3`)**. |
| **AB-D** | **Clean-NoDiacritics** (tước dấu từ text OCR sạch → `BGE-M3` & `BM25`) | **Thí nghiệm nhân quả:** đo trực tiếp mức tụt `NDCG@5` do mất dấu tiếng Việt gây ra. |
| **P1** | **Traditional OCR:** `PaddleOCR (vi/en)` + `BGE-M3` | Mốc OCR truyền thống phổ biến. |
| **P2a** | **Layout-Aware OCR:** `Docling` *(OCR bên trong: `RapidOCR` + table/layout → Markdown)* + `BGE-M3` | Đánh giá ảnh hưởng của giữ bố cục/bảng biểu (ghi rõ engine OCR để không lẫn biến). |
| **P2b** | **Modern VLM-OCR:** `Qwen2.5-VL-3B-Instruct` (4-bit) trích xuất text/Markdown + `BGE-M3` | **Baseline OCR hiện đại mạnh** đọc dấu tiếng Việt tốt, khắc phục rủi ro PaddleOCR quá yếu. |
| **P3** | **OCR-Free Visual Retrieval:** **`vidore/colqwen2.5-v0.2`** (nền `Qwen2.5-VL-3B`, dynamic resolution, 4-bit NF4 trên T4) | Đại diện OCR-free thế hệ mới mạnh hơn `ColQwen2 v1.0`; kèm kiểm chứng **FP16 vs. 4-bit NF4** trên tập con 100 ảnh để xác nhận lượng tử hóa không làm lệch thứ hạng. |
| **P4** | **Training-Free Fusion Suite** *(đóng góp thực nghiệm phụ; tune trên Dev 30%, đánh giá trên Test 70%)* | So sánh sòng phẳng: **(a) Min-Max CombSUM**, **(b) Z-Score Fusion**, **(c) Fixed Weighted RRF**, **(d) Oracle-by-Level RRF** (chọn $w$ tối ưu theo từng mức trên Dev), và **(e) Quality-Aware Adaptive RRF** (Laplacian sharpness, kiểm chứng không vòng lặp trên tập ảnh thật `MC-OCR 2021`). |

### 5.2. Generator Chống phụ thuộc API Đóng & Judge Chống thiên vị Cùng họ
- **2 Generator cố định (`temperature=0.0`, `top-3` ngữ cảnh):**
  1. **Generator mã nguồn mở (`Qwen2.5-VL-3B-Instruct` chạy local trên T4):** đảm bảo tái lập dài hạn năm 2027 không phụ thuộc vòng đời API đóng.
  2. **`Gemini 2.5 Flash` (API):** đại diện VLM thương mại mạnh.
- **2 Chế độ ngữ cảnh rõ ràng:**
  - **`image-context`:** truyền top-3 **ảnh** truy xuất được vào Generator (cô lập thuần túy chất lượng khâu Retrieval).
  - **`native-context`:** `P1/P2a/P2b` truyền **text/Markdown OCR** vào Generator, `P3/P4` truyền **ảnh** (đo trực tiếp hiệu ứng lan truyền lỗi OCR sang khâu sinh câu trả lời).
- **Đánh giá QA không thiên vị:**
  - `ANLS` (ngưỡng `0.5`) cho toàn bộ cấu hình.
  - **Cross-family LLM-as-a-Judge:** dùng `Gemini 2.5 Flash` chấm điểm câu trả lời của **`Qwen2.5-VL-3B`** (khác họ mô hình hoàn toàn, loại thiên vị tự chấm).
  - **Kiểm định người chấm:** chấm độc lập **100 mẫu** bởi **2 người chấm**, báo cáo **Cohen's $\kappa$** (liên người chấm và người–Judge) cùng Spearman $\rho$.

### 5.3. Bộ Chỉ số Thống kê & OCR Chặt chẽ
- **Truy xuất:** `Recall@1`, `Recall@5`, `NDCG@5` kèm **khoảng tin cậy 95% (Bootstrap 95% CI)**; kiểm định sự khác biệt bằng **two-sided paired bootstrap** có **hiệu chỉnh đa so sánh Holm–Bonferroni**; kiểm định tương tác `Ngôn ngữ × Mức nhiễu` trên cặp `ViInfographicVQA` vs. `ViDoRe InfoVQA`.
- **Chất lượng OCR tiếng Việt:** chuẩn hóa Unicode `NFC`, căn chỉnh chuỗi ở mức ký tự/từ để báo đầy đủ **`CER`**, **`WER`**, **`CER không dấu`** và **`DER`** (tỷ lệ lỗi riêng do sai/mất dấu thanh).
- **Phân tích lỗi & Chi phí hệ thống:** Error Taxonomy phân loại lỗi điển hình + bảng `Indexing time (s/ảnh)`, `Query latency (ms)`, `Peak VRAM (MB)` và chi phí API.

---

## 6. Trạng thái Mã nguồn Hiện tại & Kế hoạch Nâng cấp v2.0 Trước Khi Chạy T4

Hiện tại khung mã nguồn **v1.0** đã hoàn thiện, kiểm thử mock pass 100% và đồng bộ lên GitHub (`https://github.com/tptai1314/ViScanRAG`). Trước khi chạy thực nghiệm quy mô đầy đủ trên GPU T4 16GB, mã nguồn sẽ được nâng cấp theo đúng thiết kế **v2.0** qua **3 đợt ngắn**:

| Đợt | Phạm vi nâng cấp mã nguồn | Tệp ảnh hưởng chính |
| :--- | :--- | :--- |
| **Đợt 1 — Dữ liệu v2.0** | Tải `vidore/infovqa_test_subsampled` (500 ảnh) + tích hợp bản gốc `MC-OCR 2021`; nâng quy mô `500 ảnh / 200 QA` mỗi miền; thêm chia `Dev 30% / Test 70%`, lọc chống trùng sê-ri `ViOCRVQA`; hỗ trợ sinh nhiễu **3 seeds**. | `configs/experiment.yaml`, `src/data/build_public_benchmark.py`, `src/data/degrade.py` |
| **Đợt 2 — Pipeline & Thống kê v2.0** | Nâng `P3` lên `vidore/colqwen2.5-v0.2` (+ test FP16 vs 4-bit); bổ sung `BM25`, `P2b` (`Qwen2.5-VL` VLM-OCR), thí nghiệm tước dấu `Clean-NoDiacritics`, bộ chỉ số `CER/WER/DER`; thêm `CombSUM`, `Z-Score`, `Oracle-by-Level` tune trên Dev; thêm open-source Generator `Qwen2.5-VL`, `Holm–Bonferroni`, `95% CI`, `Cohen's κ`. | `src/pipelines/p1..p4*.py`, `src/generation/`, `src/eval/qa_metrics.py`, `src/eval/analyze_results.py`, `notebooks/run_viscanrag_t4.ipynb` |
| **Đợt 3 — Smoke-test 20 ảnh & Bài báo** | **Chạy thử thật toàn pipeline trên 20 ảnh trên GPU T4 (`float16`, không `bf16`)** để xử lý triệt để mọi lỗi runtime trước khi chạy full 2.100 ảnh; mở rộng `paper/references.bib` lên **20–30 trích dẫn** (*OHRBench ICCV 2025*, *ViDoRe v2*, *InfographicVQA*, *Qwen2.5-VL*, *BM25*...), ẩn danh repo trong `paper/main.tex` cho double-blind. | `paper/main.tex`, `paper/references.bib`, `PLAN.md` |

---

## 7. Lộ trình Thực thi Khả thi (Ước lượng 4–5 Tuần)

- **Tuần 1:** Hoàn tất Đợt 1–2 nâng cấp code v2.0 + **chạy smoke-test thật trên 20 ảnh trên GPU T4 16GB** để chốt 0 lỗi kỹ thuật; kiểm tra thủ công 100 truy vấn `ViOCRVQA` và tải tập phụ ảnh thật `MC-OCR 2021`.
- **Tuần 2:** Chạy Retrieval toàn bộ trên GPU T4 (`BM25`, `P1`, `P2a`, `P2b`, `P3 ColQwen2.5-v0.2`, thí nghiệm `Clean-NoDiacritics`, kiểm chứng FP16 vs 4-bit và 3 seed nhiễu).
- **Tuần 3:** Chạy `P4` Fusion Suite (tune trên `Dev 30%`, đánh giá trên `Test 70%` + ảnh thật `MC-OCR 2021`), chạy 2 Generator (`Qwen2.5-VL` + `Gemini 2.5 Flash`) ở chế độ `image` & `native`, chạy cross-family Judge và hoàn tất **100 mẫu chấm tay (2 người chấm)**.
- **Tuần 4–5:** Chạy phân tích thống kê (`Holm–Bonferroni`, `95% CI`, tương tác `Ngôn ngữ × Mức nhiễu`, `Cohen's κ`), xuất tự động biểu đồ 300 DPI/PDF & bảng LaTeX, viết bản thảo 8–10 trang chuẩn **Springer CCIS** (20–30 tài liệu tham khảo), ẩn danh double-blind và hoàn thiện theo góp ý GVHD.

---

## 8. Phụ lục: Giải thích các Thuật ngữ Chính

| Thuật ngữ | Giải thích ngắn gọn trong ngữ cảnh đề tài |
| :--- | :--- |
| **Domain-Matched EN Control** | Đối chứng **cùng miền nội dung 1-đối-1**: so `ViInfographicVQA` (Infographic tiếng Việt) với `ViDoRe InfoVQA` (Infographic tiếng Anh) cùng 500 ảnh / 200 QA / 3 mức nhiễu để tách biệt tác động ngôn ngữ khỏi loại nội dung. |
| **Clean-NoDiacritics Ablation** | Thí nghiệm nhân quả: tước toàn bộ dấu tiếng Việt khỏi văn bản OCR sạch rồi truy xuất lại nhằm chứng minh trực tiếp việc mất dấu thanh làm tụt bao nhiêu điểm `NDCG@5`. |
| **Dev/Test Split (30/70)** | Tách tập tinh chỉnh siêu tham số Fusion (`Dev 30%`) khỏi tập đánh giá báo cáo (`Test 70%`) để loại bỏ hoàn toàn rò rỉ dữ liệu (*hyperparameter leakage*). |
| **CombSUM, Z-Score & Oracle-by-Level** | Các baseline kết hợp điểm/thứ hạng chuẩn dùng để kiểm định xem `Weighted RRF` và `Quality-Aware Adaptive RRF` có thực sự vượt trội hơn các phương pháp gộp đơn giản hay không. |
| **VLM-OCR (`P2b`) & GT-OCR Upper Bound** | `P2b` dùng VLM hiện đại (`Qwen2.5-VL`) làm OCR để tránh mốc OCR quá yếu; `GT-OCR` dùng text chuẩn để tách lỗi đọc chữ khỏi lỗi truy xuất. |
| **Holm–Bonferroni & 95% CI** | Hiệu chỉnh ngưỡng ý nghĩa thống kê khi thực hiện nhiều phép so sánh cặp đồng thời, kèm khoảng tin cậy 95% (bootstrap) thay vì chỉ dựa vào một p-value đơn lẻ. |
| **Cross-Family Judge & Cohen's $\kappa$** | Dùng mô hình khác họ (`Gemini 2.5 Flash`) chấm đầu ra của `Qwen2.5-VL` để tránh thiên vị cùng họ, xác thực bằng **Cohen's $\kappa$** trên 100 mẫu do 2 người chấm độc lập. |
| **CER, WER & DER** | `CER`/`WER`: tỷ lệ lỗi ký tự/từ của OCR (hiệu chuẩn độ khó từng mức nhiễu). `DER`: tỷ lệ từ tiếng Việt đúng chữ cái gốc nhưng sai/mất dấu thanh sau khi chuẩn hóa Unicode `NFC`. |

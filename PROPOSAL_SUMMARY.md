# ĐỀ XUẤT Ý TƯỞNG NGHIÊN CỨU KHOA HỌC (TÓM TẮT GỬI GVHD)

**Kính gửi Thầy/Cô,**  
Em xin gửi tóm tắt đề xuất đề tài nghiên cứu khoa học hướng tới hội nghị **TAIMMA 2027** để Thầy/Cô xem xét và cho ý kiến góp ý về phạm vi và phương pháp thực nghiệm.

---

## 1. Tên đề tài dự kiến
- **Tiếng Anh:** *ViScanRAG: Evaluating OCR-Based and OCR-Free Multimodal RAG on Degraded Vietnamese Documents*
- **Tiếng Việt:** *ViScanRAG: Đánh giá và So sánh các kiến trúc Multimodal RAG có OCR và không OCR trên tài liệu tiếng Việt dưới điều kiện suy giảm chất lượng bản scan*
- **Mục tiêu công bố:** Hội nghị quốc tế **TAIMMA 2027** (độ dài dự kiến 8–10 trang).

---

## 2. Động lực & Khoảng trống nghiên cứu (Research Gap)
Các hệ thống truy xuất tài liệu đa phương thức không cần OCR (OCR-free Visual Retrieval như *ColPali*, *ColQwen2*, *VisRAG* — ICLR 2025) đang đạt kết quả nổi bật trên các benchmark tiếng Anh sạch (*ViDoRe*, *DocVQA*), dẫn đến giả định phổ biến rằng truy xuất trực tiếp trên ảnh luôn vượt trội hơn hướng OCR truyền thống.

Tuy nhiên, trong bối cảnh **tiếng Việt**, vẫn tồn tại hai khoảng trống lớn chưa được kiểm chứng:
1. Các nghiên cứu trước về tiếng Việt (*ViOCRVQA*, *ViTextVQA*, *ViInfographicVQA*, *Vintern-1B*) mới dừng ở bài toán **Single-image VQA** (đưa sẵn 1 ảnh để hỏi–đáp), chưa đánh giá khâu **Truy xuất (Retrieval) trong hệ thống Multimodal RAG** trên kho nhiều tài liệu.
2. Chưa có nghiên cứu định lượng **độ bền (robustness)** và **tốc độ suy giảm hiệu năng** của OCR-based so với OCR-free khi chất lượng ảnh tài liệu tiếng Việt xuống cấp (mờ, nghiêng, độ phân giải thấp, nhiễu bóng đổ do scan/chụp điện thoại), đặc biệt là tác động của **lỗi mất/nhầm dấu thanh tiếng Việt**.

---

## 3. Câu hỏi nghiên cứu (Research Questions)
- **RQ1 (Hiệu năng gốc):** Trên ảnh tài liệu tiếng Việt sạch, OCR-free (`ColQwen2`) có vượt trội hơn OCR-based (`PaddleOCR` / `Docling` + `BGE-M3`) không?
- **RQ2 (Độ bền dưới nhiễu scan):** Khi chất lượng ảnh suy giảm theo 3 mức `Clean → Mild → Severe`, kiến trúc nào giữ hiệu năng ổn định hơn và tiếng Việt bị tụt mạnh hơn tiếng Anh (`ViDoRe`) bao nhiêu phần trăm?
- **RQ3 (Đặc thù miền nội dung & lỗi tiếng Việt):** Mỗi kiến trúc mạnh/yếu ở loại nội dung nào (*văn bản in, biểu đồ/bố cục, scene text*), tỷ lệ lỗi dấu tiếng Việt (`DER`) chiếm bao nhiêu, và kiến trúc **Hybrid RRF** có khắc phục được điểm yếu của từng nhánh đơn lẻ hay không?

---

## 4. Thiết kế Dữ liệu (100% từ các Dataset đã công bố bài báo)
Để đảm bảo tính khách quan và khả năng tái lập cao (không dùng dữ liệu tự thu thập hay nguồn chưa qua phản biện), em áp dụng quy trình chuyển đổi chuẩn VQA → Multimodal RAG (tương tự *ViDoRe* / *VisRAG*) trên tập `test` của **4 bộ dữ liệu đã công bố chính thức**, cố định `seed=42`:

| Dataset công bố (Paper chính thức) | Vai trò / Miền nội dung | Số ảnh Corpus | Số câu hỏi QA | Chế độ nhiễu |
| :--- | :--- | :---: | :---: | :--- |
| **ViOCRVQA** *(Multimedia Systems 2025, UIT)* | Văn bản in & đa dạng font tiếng Việt | 150 | 60 | `Clean → Mild → Severe` |
| **ViInfographicVQA** *(AAAIW 2026, AI VIETNAM Lab & NEU)* | Biểu đồ, bảng biểu & bố cục phức tạp | 150 | 60 | `Clean → Mild → Severe` |
| **ViTextVQA** *(Expert Systems with Applications 2025, UIT)* | Chữ tiếng Việt trên nền tự nhiên | 150 | 60 | `Clean → Mild → Severe` |
| **ViDoRe DocVQA** *(ICLR 2025 / WACV 2021)* | Tài liệu PDF tiếng Anh *(Control EN vs. VI)* | 100 | 100 | `Clean → Severe` |
| **Tổng cộng** | | **550** | **280** | |

- **Mô hình suy giảm bản scan (`Augraphy` + `OpenCV`, cố định seed):**
  - **Clean:** Ảnh gốc chuẩn hóa (200 DPI).
  - **Mild (Scan văn phòng):** 135 DPI, xoay nghiêng ±3°, nén JPEG 60%.
  - **Severe (Scan cũ / chụp điện thoại):** 80 DPI, mờ Gaussian, xoay ±7°, nhiễu hạt và bóng đổ ánh sáng.

---

## 5. Phương pháp & Thiết lập Thực nghiệm

### 4 Kiến trúc so sánh
- **P1 (Traditional OCR Baseline):** `PaddleOCR (vi)` + `BGE-M3`.
- **P2 (Layout-Aware OCR):** `Docling` (chuyển ảnh sang Markdown giữ bố cục) + `BGE-M3`.
- **P3 (OCR-Free Visual Retrieval):** `ColQwen2` (lượng tử hóa 4-bit, truy xuất trực tiếp bằng MaxSim).
- **P4 (Đề xuất — Hybrid Fusion):** Kết hợp xếp hạng của `P2` và `P3` bằng **Weighted Reciprocal Rank Fusion (RRF)** kèm thí nghiệm ablation trọng số $w \in [0.2, 0.7]$.
- **Kiểm soát biến:** Cố định cùng một mô hình sinh câu trả lời (**Generator: `Gemini 2.5 Flash`**) và quy chuẩn toàn bộ phép đo truy xuất về **cấp độ ảnh (Image/Page-level)** để so sánh công bằng giữa P1–P4.

### Bộ chỉ số đánh giá
- **Truy xuất (Retrieval):** `Recall@1`, `Recall@5`, `NDCG@5`.
- **Chất lượng trả lời (End-to-End QA):** `ANLS`, `LLM-as-a-Judge (1–5)` (kèm kiểm tra đồng thuận người chấm trên 30 mẫu).
- **Phân tích đặc thù tiếng Việt:** **Diacritic Error Rate (`DER`)** — tỷ lệ lỗi sai/mất dấu tiếng Việt của OCR khi ảnh bị mờ, và phân loại 30 ca lỗi điển hình (Error Taxonomy).
- **Hiệu năng hệ thống:** Thời gian lập chỉ mục (s/ảnh), độ trễ truy vấn (ms), VRAM & chi phí API.

---

## 6. Đóng góp dự kiến & Tiến độ hiện tại
- **Đóng góp chính:** (1) Bộ thực nghiệm chuẩn hóa đầu tiên đánh giá độ bền OCR-based vs. OCR-free Multimodal RAG cho tiếng Việt dưới nhiễu scan; (2) Phân tích định lượng ngưỡng sụp đổ của OCR, vai trò của dấu thanh (`DER`) và chênh lệch suy giảm tiếng Việt vs. tiếng Anh; (3) Giải pháp **Hybrid RRF** gọn nhẹ cải thiện độ bền trên cả ảnh mờ lẫn bố cục biểu đồ.
- **Tiến độ đã hoàn thành (Tuần 1):** Đã dựng xong mã nguồn cơ sở trên GitHub (`https://github.com/tptai1314/ViScanRAG`), tải và xác thực đủ 4 bộ dữ liệu công bố có bài báo phản biện, đóng gói hoàn chỉnh **550 ảnh corpus + 280 QA** và sẵn sàng chạy sinh nhiễu + thực nghiệm P1–P4 trong 3 tuần tiếp theo (tổng lộ trình **4 tuần**, chạy trên GPU T4 16GB Colab/Kaggle + Gemini API).

---

## 7. Nội dung xin ý kiến Thầy/Cô
1. Tên đề tài và phạm vi 3 câu hỏi nghiên cứu (RQ1–RQ3) như trên đã đủ chặt chẽ và phù hợp với hội nghị TAIMMA 2027 chưa ạ?
2. Việc kết hợp **3 bộ dữ liệu tiếng Việt đã công bố (`ViOCRVQA`, `ViInfographicVQA`, `ViTextVQA`, giả lập nhiễu `Clean → Mild → Severe`) + `ViDoRe DocVQA` (đối chứng tiếng Anh)** đã đủ thuyết phục về mặt dữ liệu chưa, hay Thầy/Cô đề xuất bổ sung thêm tập ảnh chụp thật (ví dụ bản chính thức của *MC-OCR 2021 — IEEE RIVF 2021*) ạ?
3. Ở phần đóng góp phương pháp (**P4**), Thầy/Cô khuyên em nên giữ ở mức **Weighted RRF gọn nhẹ + phân tích đánh đổi Accuracy–Latency–Cost**, hay mở rộng thêm cơ chế tự động điều chỉnh trọng số theo độ mờ ảnh (Quality-Aware Adaptive Fusion) ạ?

Em rất mong nhận được góp ý từ Thầy/Cô để triển khai giai đoạn thực nghiệm. Em xin cảm ơn Thầy/Cô!

---

## 8. Phụ lục: Giải thích các thuật ngữ chính

| Thuật ngữ | Giải thích ngắn gọn trong ngữ cảnh đề tài |
| :--- | :--- |
| **Multimodal (Đa phương thức)** | Xử lý đồng thời nhiều dạng dữ liệu (*modalities*), cụ thể trong đề tài là kết hợp **văn bản câu hỏi** và **hình ảnh trang tài liệu** (chứa chữ, bảng biểu, biểu đồ, bố cục). |
| **RAG** (*Retrieval-Augmented Generation*) | Kiến trúc gồm 2 bước: **(1) Truy xuất (Retrieval)** tìm top-$k$ tài liệu liên quan nhất từ kho dữ liệu, sau đó **(2) Sinh câu trả lời (Generation)** dựa trên tài liệu tìm được để giảm bịa thông tin. |
| **Multimodal RAG vs. VQA** | **VQA** đưa sẵn đúng 1 ảnh để hỏi–đáp; **Multimodal RAG** phải tự **tìm đúng ảnh/trang** trong kho hàng trăm tài liệu trước rồi mới trả lời. |
| **OCR-Based RAG (`P1`, `P2`)** | Quét chữ từ ảnh thành văn bản (Traditional OCR `PaddleOCR` hoặc Layout-Aware OCR `Docling` xuất Markdown giữ bảng) rồi tìm kiếm bằng vector văn bản (`BGE-M3`). |
| **OCR-Free / Vision-First (`P3`)** | Bỏ qua bước OCR; dùng mô hình thị giác–ngôn ngữ (`ColQwen2`) cắt ảnh thành các ô (*patches*), mã hóa trực tiếp thành vector và so khớp với câu hỏi qua cơ chế **MaxSim**. |
| **Hybrid Fusion / Weighted RRF (`P4`)** | Gộp thứ hạng của `P2` và `P3` bằng công thức **Reciprocal Rank Fusion** có trọng số $w$, tận dụng ưu điểm của cả nhánh OCR lẫn nhánh nhìn ảnh mà không cần huấn luyện lại. |
| **Scan Degradation** | Giả lập suy giảm chất lượng bản scan/chụp điện thoại (`Clean → Mild → Severe`): hạ độ phân giải (DPI), xoay nghiêng, mờ Gaussian, nén JPEG, nhiễu hạt và bóng đổ. |
| **Control Benchmark (EN vs. VI)** | Tập đối chứng tiếng Anh (`ViDoRe DocVQA`, ICLR 2025) chịu cùng kịch bản suy giảm ảnh để tách biệt mức tụt hiệu năng do đặc thù chữ/dấu tiếng Việt so với tiếng Anh. |
| **Recall@k & NDCG@5** | **Recall@k:** tỷ lệ câu hỏi tìm được đúng ảnh đáp án trong top $k$. **NDCG@5:** chấm thêm chất lượng thứ hạng (tìm đúng ở vị trí #1 điểm cao hơn #5). |
| **ANLS & LLM-as-a-Judge** | **ANLS:** đo độ tương đồng chuỗi ký tự với đáp án chuẩn (chuẩn DocVQA). **LLM-as-a-Judge:** dùng `Gemini 2.5 Flash` chấm điểm câu trả lời thang 1–5 (có kiểm tra chéo người chấm). |
| **DER** (*Diacritic Error Rate*) | Tỷ lệ từ tiếng Việt bị OCR đọc đúng chữ cái gốc nhưng **sai hoặc mất dấu thanh/dấu mũ** (ví dụ *"báo cáo"* → *"bao cao"*). |
| **4-bit Quantization & Ablation** | **4-bit Quantization:** nén trọng số mô hình để `ColQwen2` chạy vừa GPU T4 16GB. **Ablation Study:** thay đổi từng thành phần/trọng số để đo đóng góp thực sự của từng yếu tố. |

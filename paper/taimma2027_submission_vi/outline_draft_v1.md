# ViScanRAG: Dàn ý kỹ thuật (nháp v1, 2026-12-10)

> File nháp nội bộ, KHÔNG nộp. Mỗi khối `¶` = 1 đoạn văn tương lai trong `main.tex`.
> Mỗi khối có 4 lớp: **C** = Claim (ý chốt) · **E** = Evidence (dữ kiện cứng) · **R** = Context & Citations (đối chiếu / nguồn) · **B** = Boundary (giới hạn / ngoại lệ).
> Toàn bộ số liệu lấy từ `results/*.csv` (commit `18d4080` + diff chưa commit của `paper/tables/`). Số % = giá trị CSV × 100, làm tròn 2 chữ số. Test split: VI `n = 315` (3 miền × 105), EN `n = 105`.
> Cờ: `[OK]` = đã có số liệu/artifact · `[TODO]` = cần chạy/tạo thêm trước khi viết · `[RISK]` = điểm reviewer dễ bắt bẻ · `[BIB-MISSING]` = cần thêm BibTeX (chưa có trong `references.bib`, phải kiểm tra nguồn gốc trước khi thêm).

---

## 0. Quy chuẩn hội nghị & Quy ước cố định (dùng thống nhất toàn bài)

### 0.0 Ràng buộc chính thức TAIMMA 2027 (Springer LNCS)

- **Template:** Springer LNCS (`\documentclass[runningheads]{llncs}`, `\bibliographystyle{splncs04}`; text area chuẩn `12.2 cm × 19.3 cm`). Nộp qua Microsoft CMT (`TAIMMA2027`).
- **Định dạng nộp & giới hạn trang:** **Full paper: 12–15 trang** (Short paper ≥ 6 trang). Mục tiêu bài này: **13–14 trang LNCS** (đủ an toàn ≥ 12 và ≤ 15, tính cả References).
- **Quy trình phản biện:** **Single-blind** (KHÔNG ẩn danh). Bắt buộc ghi đầy đủ họ tên tác giả, đơn vị công tác (kèm địa chỉ đầy đủ), và email (`\author`, `\institute`, `\email`); có thể đặt link repo GitHub thật (`https://github.com/tptai1314/ViScanRAG`).
- **Hình & bảng:** Cấm ảnh/sơ đồ AI-generated (toàn bộ Fig. 1–5 phải vẽ bằng mã vector TikZ/matplotlib và ảnh thật từ benchmark). Mọi hình/bảng/văn bản **tuyệt đối nằm trong khung 12.2 cm** (không overflow lề) và **100% được dẫn chiếu trong thân bài** (`Fig.~\ref{...}`, `Table~\ref{...}`). Lưu ý cỡ chữ đồ thị: xuất matplotlib ở tỷ lệ gần `12.2 cm` (`figsize ≈ (7.0, 2.9)`–`(7.5, 3.2)` thay vì `11.5 in`) để chữ không bị thu nhỏ dưới 7 pt.
- **Đạo văn & tiêu chí chấm:** Quét trùng lặp văn bản; ≥ 3 phản biện chấm theo *originality, relevance, methodological/technical quality, clarity, contribution*.

**Dự toán ngân sách trang thực tế (mục tiêu 13.5–14.8 trang LNCS; ≤ 15 trang):**

| Phần | Số đoạn (`¶`) | Ngân sách trang LNCS | Bảng / Hình gắn kèm |
| :--- | :---: | :---: | :--- |
| Title, Authors, Abstract, Keywords | 1 | 0.6 | — |
| 1. Introduction | 5 | 1.3 | — |
| 2. Related Work | 4 | 1.2 | — |
| 3. ViScanRAG Benchmark | 5 | 2.0 | Fig. 1, Tab. 1 |
| 4. Systems, Generator & Metrics | 6 | 1.7 | Công thức RRF/CombSUM/DER |
| 5. Experimental Setup | 1 | 0.5 | Audit FP16 vs NF4 |
| 6. Results & Analysis (RQ1–RQ3 + Efficiency + Case) | 12–14 | 5.2–5.8 | Tab. 2–6, Fig. 2–5 (~3.5 trang riêng hình/bảng) |
| 7. Limitations & 8. Conclusion | 5 | 0.8 | — |
| References (~28–32 mục `splncs04`) | — | 1.0–1.1 | — |
| **Tổng cộng** | **35–37** | **~14.3–15.0 trang** | **6 bảng, 5 hình** |

*(Phương án nén chủ động để không vượt 15 trang: (i) gộp `¶6.5` (DER) và `¶6.6` (BM25 vs BGE-M3) thành 1 đoạn/tiểu mục gắn trực tiếp với Tab. 4; (ii) rút `¶6.10` (phân tích bổ trợ P2b/P3) còn 2–3 câu trong `¶6.8` và đẩy bảng 30 ca lỗi / bảng chéo sang phụ lục hoặc repo; (iii) giữ Tab. 3 & Tab. 5 ở `\footnotesize`/`\scriptsize` vừa khít `12.2 cm`. Nếu < 12 trang: mở lại đầy đủ `¶6.10` và trích dẫn đối chiếu OCR trong worked example `¶6.14` — tuyệt đối không độn chữ.)*

### 0.1 Quy ước thuật ngữ & Tên module (khóa code → tên trong bài)

- **Khóa thuật ngữ kiến trúc dùng thống nhất từ Abstract đến Conclusion:** chỉ dùng 3 cụm cố định: **OCR-based pipelines** (`P1`, `P2a`, `P2b`, và lexical `B0`), **OCR-free visual retrieval** (`P3`), và **training-free fusion** (`F-MM`, `F-Z`, `RRF-Fixed`, `RRF-Oracle`, `RRF-Adaptive`). Không xoay vòng từ đồng nghĩa ("hai họ kiến trúc", "OCR-driven", "vision-only"...).

| Code key | Tên cố định trong bài | Mô tả 1 dòng |
| :--- | :--- | :--- |
| `p1` | **P1 (PaddleOCR + BGE-M3)** | OCR cổ điển, `lang=vi/en`, chunk 384 từ / overlap 64, max-pooling theo ảnh |
| `p2` | **P2a (Docling/RapidOCR + BGE-M3)** | Docling `InputFormat.IMAGE` → Markdown, OCR nội bộ RapidOCR, table structure bật |
| `p2b` | **P2b (Qwen2.5-VL-3B OCR + BGE-M3)** | VLM-OCR 4-bit NF4, `max_side = 768`, `max_new_tokens = 384` |
| `p3` | **P3 (ColQwen2.5)** | `vidore/colqwen2.5-v0.2`, 4-bit NF4, MaxSim late interaction |
| `bm25_*` | **B0 (BM25)** | Okapi BM25 (`k1 = 1.5`, `b = 0.75`) trên text OCR của P1 hoặc P2b, tách từ `underthesea` |
| `combsum_minmax` | **F-MM (CombSUM, Min-Max)** | Fusion điểm chuẩn hóa Min-Max, P2b + P3 |
| `combsum_zscore` | **F-Z (CombSUM, Z-score)** | Fusion điểm chuẩn hóa Z-score, P2b + P3 |
| `p4` | **RRF-Fixed** | Weighted RRF, `k = 60`, 1 trọng số chung chọn trên Dev |
| `p4_oracle_level` | **RRF-Oracle** | Weighted RRF, trọng số riêng cho từng mức nhiễu (chọn trên Dev) |
| `p4_adaptive` | **RRF-Adaptive** | Quality-aware RRF, trọng số OCR theo độ nét Laplacian của từng ảnh |

- **[RISK]** Bỏ hoàn toàn nhãn "P4 (Ours)" / "Proposed Hybrid" trong `main.tex` cũ và Fig. 1 cũ: fusion là baseline có sẵn (\cite{cormack2009rrf}, \cite{fox1994combsum}), đóng góp của bài là benchmark + phân tích. Bảng LaTeX hiện dùng "P4 (Weighted RRF, Fixed)"; cần đổi `PIPELINE_DISPLAY` trong `src/eval/export_latex_tables.py` cho khớp bảng trên.

### 0.2 Bảng / Hình (đánh số dự kiến)

| ID trong bài | Nguồn | Trạng thái |
| :--- | :--- | :--- |
| **Tab. 1** Dataset statistics | `data/annotations/benchmark_corpus.csv`, `benchmark_qa.jsonl` | `[TODO]` tạo mới (số đã tính, xem ¶3.2) |
| **Tab. 2** Main VI results (R@1, NDCG@5, ANLS × 3 mức) | `paper/tables/tab_main_results.tex` | `[OK]`, đổi tên hàng theo 0.1 |
| **Tab. 3** Per-domain NDCG@5 (Clean/Severe) | `paper/tables/tab_domain_results.tex` | `[OK]` |
| **Tab. 4** Diacritic diagnostics (No-Diacritics ablation, BM25 vs BGE-M3, CER/DER) | `results/ablation_bm25_diacritics_p1.csv`, `..._p2b.csv`, `der_p*_summary.csv` | `[TODO]` tạo mới |
| **Tab. 5** EN vs VI matched infographic | `paper/tables/tab_en_vs_vi.tex` + `results/en_vs_vi_interaction.json` | `[OK]`, thêm cột p-value tương tác |
| **Tab. 6** Efficiency | `paper/tables/tab_system_efficiency.tex` | `[OK]` (bản chưa commit, cột Gen latency) |
| **Fig. 1** Kiến trúc | `src/eval/plot_architecture_and_cases.py` | `[TODO]` vẽ lại: đang hardcode 550/280, ViDoRe DocVQA, ColQwen2, Gemini 2.5 Flash, "Fuse P2 + P3" |
| **Fig. 2** (a) VI NDCG@5 theo mức nhiễu; (b) VI vs EN relative drop | `src/eval/plot_paper_figures.py` | `[TODO]` thêm đường F-Z; sửa legend (b) "Vietnamese (3 benchmarks)" → "ViInfographicVQA (VI)"; sửa nhãn trục "200/135/80 DPI" (xem ¶3.5 B) |
| **Fig. 3** (a) Severe NDCG@5 theo miền; (b) RRF Dev curve theo `w` | như trên | `[TODO]` thêm cột F-Z ở (a) |
| **Fig. 4** (a) DER theo miền; (b) Accuracy vs latency | như trên | `[TODO]` thêm F-Z ở (b) |
| **Fig. 5** Worked example | `results/figures/fig5_qualitative_case.png` | `[TODO]` chọn lại case: hiện đang vẽ `vitextvqa_021` (cả 5 hệ đều trượt), không minh họa được cơ chế |

---

## Xương sống câu chuyện (3 câu, dùng để kiểm tra mọi đoạn có phục vụ nó không)

1. Trên ảnh chứa chữ tiếng Việt, nhánh **OCR-free visual retrieval** (`P3`) vượt có ý nghĩa thống kê các nhánh **OCR-based** cổ điển (`P1`, `P2a`) ở mọi mức suy giảm, đồng thời đạt mức ngang hoặc cao hơn VLM-OCR (`P2b`) trên ảnh sạch (`p_holm = 0.118`) và mở rộng khoảng cách có ý nghĩa khi ảnh bị suy giảm (`Mild`: `p_holm = 0.0024`; `Severe`: `p_holm = 0.021`). *(Lưu ý: vai trò `P2a` phụ thuộc kết quả xác minh model tiếng Việt của RapidOCR ở Phụ lục A #1.)*
2. Hiệu năng của các nhánh **OCR-based** phụ thuộc nặng vào dấu thanh tiếng Việt: tước dấu trên văn bản OCR sạch (phía tài liệu) khiến `P2b` giảm 35.74 pp NDCG@5, lớn gấp 4.4 lần mức giảm do nhiễu Severe (8.21 pp) — cần đối chiếu thêm điều kiện tước dấu cả hai phía (Phụ lục A #2) để tách phần *mất thông tin dấu* khỏi *lệch dấu truy vấn–tài liệu*.
3. Với **training-free fusion** trên tiếng Việt, chuẩn hóa điểm số Z-score (`F-Z`) đạt điểm trung bình cao nhất ở cả ba mức suy giảm (chưa có kiểm định cặp `F-Z vs P3`, chỉ khẳng định theo điểm trung bình + 95% CI cho đến khi chạy Phụ lục A #3), trong khi gộp hạng thích ứng theo độ nét ảnh (`RRF-Adaptive`) thua Min-Max (`F-MM`) có ý nghĩa thống kê ở cả ba mức (`p_holm ≤ 0.0112`).

---

## Abstract (1 đoạn, ~200 từ)

### ¶A
- **C:** Benchmark có kiểm soát cho multimodal RAG trên ảnh chứa chữ tiếng Việt bị suy giảm chất lượng, đối chiếu trực tiếp **OCR-based pipelines**, **OCR-free visual retrieval** và **training-free fusion**; kết quả cho thấy `P3` ngang hoặc vượt các nhánh OCR khi nhiễu tăng, `F-Z` đạt điểm trung bình cao nhất ở mọi mức, còn mất dấu thanh là điểm gãy lớn nhất của nhánh OCR.
- **E:** 1,092 ảnh / 600 truy vấn từ test split của 3 benchmark tiếng Việt (ViOCRVQA, ViInfographicVQA, ViTextVQA) và 1 đối chứng tiếng Anh cùng miền (ViDoRe InfoVQA); chia Dev/Test 30/70; 3 mức Clean/Mild/Severe. VI Test NDCG@5 Clean → Severe (`n = 315`): P1 43.91 → 33.13, P2b 71.70 → 63.49, P3 76.34 → 70.15, F-Z 78.91 → 74.10 (điểm trung bình cao nhất; Tab. 2). Tước dấu phía tài liệu: P2b 71.70 → 35.96 (`−35.74` pp).
- **R:** Đặt cạnh ColPali/ViDoRe \cite{faysse2025colpali} và OHRBench \cite{zhang2025ohrbench} (đã đo ảnh hưởng OCR lên RAG nhưng trên tài liệu tiếng Anh/Trung).
- **B:** Không viết "first"; không đưa acronym có chỉ số dưới vào abstract; không viết `F-Z` "significantly outperforms" trước khi chạy kiểm định cặp; nói rõ suy giảm là tổng hợp (synthetic) và 1 seed.

---

## 1. Introduction

### ¶1.1 Bối cảnh: OCR-based pipelines và OCR-free visual retrieval trong multimodal RAG
- **C:** Multimodal document RAG hiện theo hai hướng tiếp cận chính: **OCR-based pipelines** (đọc chữ → text embedding) và **OCR-free visual retrieval** (encode trực tiếp ảnh trang).
- **E:** **OCR-based pipelines**: OCR/layout parser (Docling \cite{livathinos2024docling}) + dense encoder đa ngôn ngữ (BGE-M3 \cite{chen2024bgem3}) trong khung RAG \cite{lewis2020rag}. **OCR-free visual retrieval**: ColPali multi-vector + late interaction trên patch ảnh \cite{faysse2025colpali}, VisRAG dùng VLM để retrieve và generate trực tiếp trên ảnh tài liệu \cite{yu2025visrag}.
- **R:** ColPali giới thiệu benchmark ViDoRe và báo OCR-free vượt pipeline OCR trên trang tài liệu \cite{faysse2025colpali}; ViDoRe V2 nâng độ khó retrieval \cite{mace2025vidorev2}.
- **B:** Các so sánh này chủ yếu trên tài liệu sạch, tiếng Anh/tiếng Pháp; chưa đo trên chữ Việt có dấu chồng tầng hay ảnh bị suy giảm. (Chỉ viết những gì bài gốc báo, không suy diễn số của họ.)

### ¶1.2 Khoảng trống 1: VQA tiếng Việt dừng ở single-image
- **C:** Các benchmark ảnh-chữ tiếng Việt đã công bố đánh giá VQA khi ảnh đáp án đã biết trước, không đo retrieval trên kho nhiều ảnh.
- **E:** ViOCRVQA (bìa sách) \cite{pham2025viocrvqa}, ViTextVQA (scene text) \cite{nguyen2025vitextvqa}, ViInfographicVQA (infographic, có cả multi-image) \cite{vandinh2026viinfographicvqa}; VLM tiếng Việt Vintern-1B \cite{doan2024vintern}.
- **R:** Đối lập với ViDoRe \cite{faysse2025colpali}: đánh giá page retrieval trên pool nhiều trang.
- **B:** ViInfographicVQA có thiết lập multi-image nhưng vẫn là VQA trên tập ảnh cho trước, không phải retrieval trên corpus; câu hỏi gốc của các bộ này thường mang tính chỉ định ("cuốn sách này"), nên phải de-contextualize/lọc mới dùng được cho retrieval (dẫn sang ¶3.3).

### ¶1.3 Khoảng trống 2: dấu thanh + suy giảm ảnh
- **C:** Chữ Việt mã hóa nghĩa từ vựng bằng dấu thanh/dấu mũ; nhiễu chụp/scan có thể xóa dấu mà vẫn giữ hình dạng chữ cái gốc, nên lỗi OCR tiếng Việt có một kênh lỗi riêng.
- **E:** Ví dụ cặp tối thiểu (lấy từ dữ liệu thật trong Fig. 5 hoặc tự chọn: "ma/má/mà/mả/mã/mạ"). Hàm `strip_vietnamese_diacritics` (NFD, bỏ ký tự `Mn`, `đ → d`) định nghĩa phép tước dấu dùng trong ¶4.6 và ¶6.4.
- **R:** OHRBench \cite{zhang2025ohrbench} đo OCR noise lan sang RAG nhưng không tách lỗi dấu; ViDoRe \cite{faysse2025colpali} không có tiếng Việt.
- **B:** Không khẳng định "OCR-free luôn bền hơn"; chỉ nêu câu hỏi. Kết quả ¶6.7 cho thấy tương tác Ngôn ngữ × Nhiễu không có ý nghĩa thống kê trên miền infographic.

### ¶1.4 Câu hỏi nghiên cứu (viết lại theo dữ liệu thật)
- **C:** 3 RQ bám đúng các phép đo đã chạy.
- **E:** RQ1: So sánh P1/P2a/P2b/P3 trên VI ở Clean/Mild/Severe và theo miền (Tab. 2, Tab. 3, Fig. 2a). RQ2: Phần mất mát của nhánh OCR do dấu thanh là bao nhiêu (No-Diacritics, DER), và nhiễu có hại VI hơn EN trên cùng miền infographic không (Tab. 4, Tab. 5)? RQ3: Fusion training-free tune trên Dev có vượt nhánh đơn tốt nhất trên Test không, và lỗi retrieval/OCR lan sang QA ra sao (Tab. 2 cột ANLS, ¶6.12)?
- **R:** RQ3 kế thừa RRF \cite{cormack2009rrf} và CombSUM \cite{fox1994combsum}.
- **B:** Bỏ RQ cũ về "MC-OCR 2021 real scans" và "LLM-as-a-Judge" vì chưa chạy.

### ¶1.5 Đóng góp (3 gạch, mỗi gạch = 1 artifact/kết quả)
- **C:** 3 đóng góp đo được.
- **E:** (i) Giao thức ViScanRAG: chuyển test split của 3 benchmark VI + 1 control EN thành page-retrieval benchmark 1,092 ảnh / 600 truy vấn (180 Dev / 420 Test), 3 mức suy giảm deterministic. (ii) So sánh có kiểm soát 4 nhánh retrieval + B0 + 5 fusion, kèm bootstrap 95% CI và Holm–Bonferroni \cite{holm1979simple}. (iii) Ba phát hiện: `P3` ngang `P2b` ở ảnh sạch và vượt có ý nghĩa dưới nhiễu (`Mild`/`Severe`) trong khi bỏ xa `P1`/`P2a`; tước dấu phía tài liệu làm `P2b` mất 35.74 pp; `F-Z` đạt điểm trung bình cao nhất còn `RRF-Adaptive` thua `F-MM` (`p_holm ≤ 0.0112`).
- **R:** Code + config + script tái lập công bố trực tiếp tại `https://github.com/tptai1314/ViScanRAG` (hội nghị áp dụng **single-blind**).
- **B:** Không gọi fusion là phương pháp đề xuất; không hứa human evaluation hay real-scan subset.

---

## 2. Related Work

### ¶2.1 OCR-based document RAG và lỗi OCR
- **C:** Pipeline OCR phổ biến nhưng lỗi OCR lan sang retrieval/generation.
- **E:** Docling: chuyển tài liệu sang Markdown giữ layout/bảng \cite{livathinos2024docling}; BGE-M3: encoder đa ngôn ngữ, hỗ trợ dense/sparse/multi-vector \cite{chen2024bgem3}; BM25 \cite{robertson2009bm25}. PaddleOCR `[BIB-MISSING: PP-OCR, Du et al., arXiv:2009.09941]`.
- **R:** OHRBench \cite{zhang2025ohrbench}: benchmark đánh giá tác động dây chuyền của OCR lên RAG, phân loại nhiễu OCR thành semantic và formatting noise.
- **B:** OHRBench dùng tài liệu PDF và không có điều kiện suy giảm ảnh có kiểm soát theo mức; không có tiếng Việt. (Kiểm tra lại bài OHRBench trước khi viết câu này.)

### ¶2.2 OCR-free visual retrieval
- **C:** OCR-free retriever biểu diễn trang bằng embedding patch và so khớp late interaction.
- **E:** ColPali (PaliGemma) và ColQwen2 \cite{faysse2025colpali}; ta dùng checkpoint `vidore/colqwen2.5-v0.2` nền Qwen2.5-VL \cite{bai2025qwen25vl}; late interaction MaxSim `[BIB-MISSING: ColBERT, Khattab & Zaharia, SIGIR 2020]`. VisRAG \cite{yu2025visrag}; ViDoRe V2 \cite{mace2025vidorev2}.
- **R:** Lượng tử hóa 4-bit NF4 theo QLoRA \cite{dettmers2023qlora} cho phép chạy trên GPU 12GB.
- **B:** Checkpoint `colqwen2.5-v0.2` là model card trên HuggingFace, không có bài báo riêng; cite \cite{faysse2025colpali} cho phương pháp, ghi model ID trong footnote.

### ¶2.3 Benchmark ảnh-chữ tiếng Việt
- **C:** VI đã có benchmark VQA theo miền, ta tái sử dụng test split của chúng.
- **E:** ViOCRVQA \cite{pham2025viocrvqa}, ViTextVQA \cite{nguyen2025vitextvqa}, ViInfographicVQA \cite{vandinh2026viinfographicvqa}, MC-OCR 2021 (biên lai chụp điện thoại) \cite{vu2021mcocr}, Vintern-1B \cite{doan2024vintern}. Đối chứng EN: InfographicVQA \cite{mathew2022infographicvqa} qua bản subsample ViDoRe \cite{faysse2025colpali}; DocVQA \cite{mathew2021docvqa}.
- **R:** ANLS từ ST-VQA \cite{biten2019stvqa}.
- **B:** MC-OCR chỉ nhắc trong Related Work / Future Work vì chưa có trong thực nghiệm. Không trích số lượng ảnh/QA của các bộ gốc nếu chưa đối chiếu với PDF trong `paper/references/` (đang có ViOCRVQA, ViTextVQA, Vintern; thiếu ViInfographicVQA).

### ¶2.4 Rank/score fusion
- **C:** Fusion training-free là baseline chuẩn để kết hợp retriever khác bản chất.
- **E:** RRF với `k = 60` \cite{cormack2009rrf}; CombSUM \cite{fox1994combsum}; chuẩn hóa Z-score cho metasearch `[BIB-MISSING: Montague & Aslam, CIKM 2001]`.
- **R:** RRF-Adaptive dùng độ nét Laplacian `[BIB-MISSING: Pech-Pacheco et al., ICPR 2000]`.
- **B:** Ta không đề xuất fusion mới; RRF-Adaptive là biến thể heuristic dùng để kiểm định giả thuyết "trọng số theo chất lượng ảnh".

---

## 3. ViScanRAG Benchmark

### ¶3.1 Tổng quan pipeline (Fig. 1)
- **C:** ViScanRAG = (dataset conversion) → (degradation) → (retrieval branches + fusion) → (generator) → (metrics).
- **E:** Input: ảnh test của 4 dataset; 3 mức Clean/Mild/Severe; 4 nhánh + B0 + 5 fusion; top-3 vào Qwen2.5-VL-3B-Instruct \cite{bai2025qwen25vl}; output: R@1, R@5, NDCG@5, ANLS, CER/WER/DER. Truy xuất trong từng pool dataset (`within_language=True` ở BGE-M3, `within_dataset=True` ở P3).
- **R:** Bố cục tương tự ViDoRe (retrieval-level) \cite{faysse2025colpali} nhưng thêm trục suy giảm.
- **B:** `[TODO]` Fig. 1 phải vẽ lại (xem 0.2); tách màu off-the-shelf (OCR, encoder, generator) và thành phần của benchmark (conversion, degradation, protocol).

### ¶3.2 Nguồn dữ liệu và quy mô (Tab. 1)
- **C:** Mọi ảnh và câu hỏi lấy từ test split của dataset có bài báo bình duyệt; chọn mẫu bằng RNG cố định.
- **E:** Tab. 1:

  | Dataset | Ảnh | Ảnh gold | Distractor | QA (Dev/Test) | Kích thước trung vị (W×H) | TB từ/câu hỏi | TB từ/đáp án |
  | :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
  | ViOCRVQA | 300 | 150 | 150 | 150 (45/105) | 600×600 | 17.7 | 3.3 |
  | ViInfographicVQA | 192 | 150 | 42 | 150 (45/105) | 1269.5×2133 | 19.3 | 5.1 |
  | ViTextVQA | 300 | 150 | 150 | 150 (45/105) | 800×600 | 10.3 | 4.5 |
  | ViDoRe InfoVQA (EN) | 300 | 150 | 150 | 150 (45/105) | 960×2133.5 | 11.5 | n/a |
  | **Tổng** | **1,092** | 600 | 492 | **600 (180/420)** | | | |

  RNG riêng cho từng dataset: `random.Random(42 + i)`, `i = 1..4` (`build_public_benchmark.py`). Mỗi truy vấn có đúng 1 ảnh gold.
- **R:** Nguồn: ViOCRVQA \cite{pham2025viocrvqa}, ViInfographicVQA (`single_test.json`) \cite{vandinh2026viinfographicvqa}, ViTextVQA \cite{nguyen2025vitextvqa}, `vidore/infovqa_test_subsampled` \cite{faysse2025colpali,mathew2022infographicvqa}.
- **B:** **[RISK]** ViInfographicVQA chỉ có 192 ảnh (cấu hình 300) do phần ảnh tải về thất bại/ưu tiên ảnh đã cache → pool VI-infographic nhỏ hơn EN (192 vs 300, 42 vs 150 distractor). Phải nêu thẳng và dùng nó để diễn giải ¶6.7. ViDoRe InfoVQA subset không có trường answer (150/150 rỗng) → EN chỉ dùng cho retrieval, không có ANLS.

### ¶3.3 De-contextualization và lọc câu hỏi
- **C:** Câu hỏi single-image được biến thành truy vấn tự đủ ngữ cảnh để có thể truy xuất trong pool.
- **E:** ViOCRVQA: 150/150 câu được de-contextualize bằng cách thay cụm chỉ định ("cuốn sách này", ...) bằng `cuốn sách "<title GT của chính ảnh đó>"`; chỉ dùng câu hỏi tác giả/NXB/dịch giả; loại câu hỏi thể loại; loại khi đáp án là chuỗi con của tiêu đề; khử trùng sê-ri bằng khóa 6 token đầu sau khi bỏ "tập/quyển/vol...". ViTextVQA: giữ câu ≥ 28 ký tự, đáp án ≥ 2 ký tự, không chứa 57 cụm chỉ định/vị trí ("này", "bên trái", "bảng hiệu", ...), bắt buộc có thực thể có tên (regex `công ty|quán|tiệm|...` + tên riêng). ViInfographicVQA: câu ≥ 40 ký tự, loại tiền tố chung chung. EN: giữ nguyên query của ViDoRe.
- **R:** Câu hỏi gốc của ViOCRVQA \cite{pham2025viocrvqa} và ViTextVQA \cite{nguyen2025vitextvqa} thiết kế cho single-image VQA.
- **B:** **[RISK]** Chèn tiêu đề GT tạo lợi thế khớp từ khóa cho nhánh OCR/BM25 trên ViOCRVQA → báo cáo và diễn giải ViOCRVQA tách riêng (Tab. 3). File audit `data/annotations/viocrvqa_manual_audit_100.csv` có cột `unique_answer_image_ok` còn trống → `[TODO]` hoặc chấm xong 100 dòng, hoặc KHÔNG tuyên bố đã kiểm tra thủ công.

### ¶3.4 Giao thức Dev/Test chống rò rỉ
- **C:** Mọi siêu tham số fusion chỉ chọn trên Dev; mọi số báo cáo lấy trên Test.
- **E:** Chia phân tầng theo dataset, `dev_ratio = 0.30`, `random.Random(42 + 999)`: mỗi dataset 45 Dev / 105 Test. Mục tiêu tune: trung bình VI Dev NDCG@5 qua 3 mức (`_dev_vi_ndcg5`). Lưới: `w_ocr ∈ {0.1, ..., 0.8}`; Adaptive `w_min ∈ {0.10, 0.15, 0.20, 0.25}`, `w_max ∈ {0.45, 0.55, 0.65, 0.75}`.
- **R:** Tránh hyperparameter leakage, khác với việc chọn `w` trực tiếp trên tập báo cáo.
- **B:** Mục tiêu tune chỉ dùng truy vấn VI → fusion không tối ưu cho EN (giải thích kết quả EN ở ¶6.8). Dev chỉ có 135 truy vấn VI, nên chọn `w` có phương sai cao.

### ¶3.5 Mô hình suy giảm ảnh có kiểm soát
- **C:** Hai mức suy giảm deterministic mô phỏng scan văn phòng (Mild) và scan cũ/chụp tay (Severe).
- **E:** Mild: thu nhỏ theo hệ số 135/200 = 0.675 (INTER_AREA) rồi phóng lại kích thước gốc (INTER_LINEAR), xoay `U(−3°, +3°)`, JPEG Q = 60. Severe: hệ số 80/200 = 0.40, Gaussian blur 3×3, xoay `U(−7°, +7°)`, gradient chiếu sáng nhân (hệ số từ [0.62, 0.78] lên [0.98, 1.05] theo 1 trục ngẫu nhiên), nhiễu Gaussian `σ = 14`, JPEG Q = 35. Seed từng ảnh: 4 byte đầu SHA-256 của `"42:<level>:<path>"` (`src/data/degrade.py`).
- **R:** Augraphy `[BIB-MISSING nếu dùng]` là lựa chọn trong code nhưng `.venv` hiện không cài augraphy → nhánh fallback OpenCV đã chạy (`[TODO]` xác nhận trên máy GPU đã sinh ảnh Package B).
- **B:** **[RISK]** Ảnh đầu vào là ảnh raster gốc (bìa 600×600, infographic ~1270×2133), không phải PDF render 200 DPI → trong bài gọi là "relative downsampling factor 0.675 / 0.40", bỏ nhãn "200/135/80 DPI" trên Fig. 1, Fig. 2a. Chỉ 1 seed (42); seeds 102/202 có trong config nhưng chưa chạy retrieval → không báo mean ± std.

---

## 4. Retrieval Systems, Generator và Metrics

### ¶4.1 Nhánh OCR: P1, P2a, P2b
- **C:** Ba nhánh OCR dùng chung encoder và chiến lược pooling, chỉ khác bộ đọc chữ.
- **E:** Chung: text → chunk 384 từ, overlap 64 → BGE-M3 (`BAAI/bge-m3`, chuẩn hóa L2, cosine) → điểm ảnh = max điểm các chunk của ảnh, top-20. P1: PaddleOCR v3 (`lang=vi`/`en`, tắt orientation/unwarping). P2a: Docling `InputFormat.IMAGE`, `do_ocr=True`, `do_table_structure=True`, `RapidOcrOptions(lang=["vi"])`. P2b: Qwen2.5-VL-3B-Instruct 4-bit NF4, prompt "Transcribe all visible text ... preserving exact Vietnamese diacritics", greedy, `max_side = 768`, `max_new_tokens = 384`, batch 4.
- **R:** \cite{chen2024bgem3}, \cite{livathinos2024docling}, \cite{bai2025qwen25vl}, PP-OCR `[BIB-MISSING]`.
- **B:** **[RISK — Ưu tiên #1]** `Docling` truyền `RapidOcrOptions(lang=["vi"])` không có `rec_model_path` có tiền lệ fallback về model mặc định tiếng Trung/Anh (`ch_PP-OCRv4`). Dấu hiệu nghi vấn rõ trong dữ liệu: `P2a` chỉ đạt `13.45` trên `ViOCRVQA Clean` và DER Mild chỉ `3.05%` (rất thấp có thể vì Clean đã mất dấu sẵn). **Phải kiểm tra ngay** trên `artifacts_cache/md_p2/clean/` xem thực tế load model nào; nếu fallback `ch_PP-OCRv4`, hoặc chạy lại P2a với `rec_model_path` Latin/VI (hoặc Docling+EasyOCR `lang=["vi"]`), hoặc ghi rõ P2a là "Docling (default RapidOCR)" và không dùng P2a làm đại diện OCR hỗ trợ tiếng Việt. **[RISK]** P2b bị giới hạn 768 px cạnh dài và 384 token đầu ra: infographic trung vị 1269.5×2133 bị thu ~0.36× và có thể bị cắt chữ → giả thuyết (chưa kiểm chứng) vì sao P2b thua P1 trên EN infographic (66.90 vs 81.54, ¶6.7).

### ¶4.2 B0: BM25 lexical baseline
- **C:** BM25 tách hiệu ứng embedding dense khỏi chất lượng text OCR.
- **E:** Okapi BM25 tự cài (`k1 = 1.5`, `b = 0.75`, IDF `log(1 + (N − df + 0.5)/(df + 0.5))`), NFC + lowercase, tách từ `underthesea.word_tokenize` cho VI, regex token cho EN; chạy trên cache text của P1 và P2b.
- **R:** \cite{robertson2009bm25}; underthesea `[BIB-MISSING: software citation]`.
- **B:** BM25 chỉ chạy trên P1 và P2b (không có P2a); không có kiểm định thống kê cho BM25 trong `significance_tests.csv`.

### ¶4.3 P3: OCR-free ColQwen2.5
- **C:** P3 encode trực tiếp ảnh trang thành multi-vector, không qua OCR.
- **E:** `vidore/colqwen2.5-v0.2`, 4-bit NF4 + double quant, batch ảnh 1, batch query 8; điểm = MaxSim qua `processor.score_multi_vector`; embedding lưu fp16.
- **R:** \cite{faysse2025colpali}, \cite{dettmers2023qlora}, ColBERT `[BIB-MISSING]`.
- **B:** Compute dtype chọn bf16 nếu GPU hỗ trợ (RTX 5070 Ti có) → khác cấu hình fp16/T4 trong README; ghi đúng dtype thực tế trong Setup.

### ¶4.4 Fusion suite (công thức)
- **C:** Năm fusion training-free cùng gộp P2b + P3, khác nhau ở việc dùng thứ hạng hay điểm.
- **E:** RRF: `s(d) = w/(k + r_OCR(d)) + (1 − w)/(k + r_VIS(d))`, `k = 60`. CombSUM: `s(d) = w·ŝ_OCR(d) + (1 − w)·ŝ_VIS(d)`, với `ŝ` là Min-Max hoặc Z-score trên top-20 của từng truy vấn; ảnh vắng mặt ở một list nhận `min(ŝ) − 0.1`. RRF-Adaptive: `w_OCR(d) = w_min + (w_max − w_min)·q(d)`, `q(d) = clip((log(1 + VarLap(d)) − log 16)/(log 1501 − log 16), 0, 1)`, VarLap tính trên ảnh xám thu về cạnh dài ≤ 800 px.
- **R:** \cite{cormack2009rrf}, \cite{fox1994combsum}; Laplacian `[BIB-MISSING]`.
- **B:** Fusion chỉ gộp P2b + P3 (không gộp P1/P2a). `[TODO]` lấy trọng số đã chọn cho F-MM, F-Z, `(w_min, w_max)` của RRF-Adaptive từ `artifacts_cache/p4_tuned_params_dev.json` (file chỉ có trên máy GPU). Từ `rrf_ablation_dev.csv` suy ra: RRF-Fixed chọn `w_OCR = 0.1` (Dev mean 71.91), RRF-Oracle chọn 0.1 / 0.2 / 0.1 cho Clean/Mild/Severe.

### ¶4.5 Generator và hai chế độ ngữ cảnh
- **C:** Một generator mở, cố định, tách lỗi retrieval khỏi lỗi lan truyền OCR.
- **E:** Qwen2.5-VL-3B-Instruct 4-bit, greedy, `max_new_tokens = 64`, top-3 kết quả, ảnh resize cạnh dài ≤ 768. `native`: P1/P2b đưa text OCR (cắt 2,500 ký tự/tài liệu), P3/fusion đưa ảnh. `image`: mọi nhánh đưa ảnh (chạy ở Severe). Prompt yêu cầu trả lời ngắn, cùng ngôn ngữ, hoặc "UNANSWERABLE".
- **R:** \cite{bai2025qwen25vl}.
- **B:** Generator cùng họ với P2b-OCR và P3 (đều nền Qwen2.5-VL) → có thể thiên vị nhánh dùng chung backbone; không có generator thứ hai, không có LLM judge hay đánh giá người (`judge_human_agreement.json` không tồn tại).

### ¶4.6 Metrics và thống kê
- **C:** Retrieval, QA và OCR được đo với CI và hiệu chỉnh đa so sánh.
- **E:** R@1, R@5, NDCG@5 (1 gold/truy vấn nên NDCG@5 = `1/log2(1 + rank)` nếu rank ≤ 5). ANLS ngưỡng τ = 0.5 \cite{biten2019stvqa}, NFC + lowercase. CER/WER (Levenshtein, NFC), CER không dấu, DER = tỷ lệ từ có dấu trong text tham chiếu mà dạng không dấu có xuất hiện trong text dự đoán nhưng với dấu khác. 95% CI: percentile bootstrap 3,000 lần. So sánh cặp: paired bootstrap 2 phía 5,000 lần; Holm–Bonferroni \cite{holm1979simple} trong từng họ (mức × ngôn ngữ × metric), m = 12 cặp/họ, 144 kiểm định. Tương tác Ngôn ngữ × Nhiễu: bootstrap độc lập (5,000) trên hiệu Δ = drop_VI − drop_EN của NDCG@5 theo từng truy vấn.
- **R:** Bootstrap `[BIB-MISSING: Efron & Tibshirani 1993]`.
- **B:** **[RISK]** CER/WER/DER đo so với output Clean của CHÍNH engine đó, không phải ground-truth OCR → là độ ổn định khi suy giảm, không phải độ chính xác OCR tuyệt đối. DER không đếm từ bị mất hẳn → là cận dưới. p nhỏ nhất đạt được = 1/5001 ≈ 0.0002, nên với `m = 12` thì `p_holm` sàn = 0.0024. **[RISK — Đồng bộ thống kê]** (i) Khi thêm 2 cặp `F-Z vs P3` và `F-Z vs P2b` ở Phụ lục A #3, số phép so sánh mỗi họ tăng từ `m = 12 → 14` (144 → 168 kiểm định), nên **toàn bộ `p_holm` trích ở ¶6.1–6.9 phải tính lại và cập nhật đồng loạt** (không trộn bảng cũ `m = 12` với cặp mới `m = 14`); (ii) sửa `num_resamples = 3000 → 5000` cho bootstrap 95% CI trong `analyze_results.py` để thống nhất 100% với `configs/experiment.yaml` (5,000 resamples cho cả CI lẫn paired bootstrap).

---

## 5. Experimental Setup

### ¶5.1 Phần cứng và kiểm toán lượng tử hóa
- **C:** Toàn bộ chạy trên 1 GPU laptop 12GB; lượng tử 4-bit gần như không đổi thứ hạng của P3.
- **E:** NVIDIA RTX 5070 Ti Laptop 12GB, Windows, chi phí API \$0. Audit FP16 vs NF4 (`results/p3_quantization_audit.json`): 100 ảnh / 100 truy vấn, R@1 87.0 vs 87.0, R@5 96.0 vs 95.0, NDCG@5 92.10 vs 91.54 (|Δ| = 0.56 pp), Spearman ρ trung bình theo truy vấn = 0.9271, VRAM 7,791.8 → 2,930.4 MB (−62.4%).
- **R:** NF4 + double quantization \cite{dettmers2023qlora}.
- **B:** Audit lấy 100 ảnh VI đầu tiên của corpus → toàn bộ là ViOCRVQA Clean, pool 100, không chia Dev/Test → không suy rộng cho scene text/infographic hay Severe.

---

## 6. Results and Analysis

### RQ1: OCR-based vs OCR-free

#### ¶6.1 Clean: P3 dẫn đầu nhánh đơn, P2b thu hẹp phần lớn khoảng cách (Tab. 2)
- **C:** Trên VI Clean, P3 cao nhất trong các nhánh đơn; VLM-OCR (P2b) gần P3 hơn nhiều so với OCR cổ điển.
- **E:** VI Test NDCG@5 (95% CI): P2a 31.70 [26.91, 36.32], P1 43.91 [39.13, 48.66], P2b 71.70 [67.11, 76.22], P3 76.34 [72.00, 80.52]. R@1: P1 99/315, P2a 75/315, P2b 200/315, P3 216/315. P3 − P1 = +32.43 pp [27.61, 37.63], p_holm = 0.0024; P2b − P1 = +27.80 pp [22.96, 32.70], p_holm = 0.0024.
- **R:** Cùng chiều với ColPali trên tài liệu EN \cite{faysse2025colpali}; điểm mới là P2b (VLM-OCR \cite{bai2025qwen25vl}) là baseline OCR mạnh mà các so sánh OCR-free thường không có.
- **B:** P3 − P2b ở Clean = +4.63 pp [0.54, 8.62], p_raw = 0.0236 nhưng p_holm = 0.118 → KHÔNG có ý nghĩa sau hiệu chỉnh; R@1 cũng không (p_holm = 0.263). Viết "P3 ngang hoặc cao hơn P2b ở Clean", không viết "vượt trội".

#### ¶6.2 Theo mức nhiễu: OCR cổ điển mất nhiều nhất, khoảng cách P3–P2b mở ra (Fig. 2a)
- **C:** Từ Clean sang Severe, P1 mất nhiều nhất cả tuyệt đối lẫn tương đối; P3 mất ít nhất trong các nhánh đơn có hiệu năng cao.
- **E:** VI NDCG@5 Clean → Mild → Severe: P1 43.91 → 40.57 → 33.13 (−10.78 pp, −24.6%); P2a 31.70 → 27.00 → 26.90 (−4.80, −15.1%); P2b 71.70 → 68.52 → 63.49 (−8.21, −11.5%); P3 76.34 → 77.54 → 70.15 (−6.19, −8.1%). P3 − P2b: Mild +9.02 pp [5.11, 12.88], p_holm = 0.0024; Severe +6.66 pp [1.98, 11.47], p_holm = 0.021.
- **R:** Bổ sung cho OHRBench \cite{zhang2025ohrbench} (lỗi OCR hại RAG) bằng trục suy giảm ảnh có kiểm soát.
- **B:** P3 Mild cao hơn Clean (+1.20 pp), nằm trong CI → nhiễu lấy mẫu; chỉ 1 seed suy giảm. P2a giảm ít về tuyệt đối vì đã ở mức thấp (floor effect), không phải vì bền.

#### ¶6.3 Theo miền & Robustness check bỏ ViOCRVQA (Tab. 3, Fig. 3a)
- **C:** Mức độ hơn/kém giữa các nhánh phụ thuộc mạnh vào miền nội dung; khi bỏ `ViOCRVQA` (câu hỏi de-contextualized), thứ tự tổng thể giữ nguyên và lợi thế độ bền của `P3` so với `P2b` còn rõ hơn.
- **E:** NDCG@5 Clean → Severe (`n = 105`/miền). `ViTextVQA`: P1 28.16 → 10.74 (R@1 12 → 9/105), P2b 58.61 → 45.33 (−13.28), P3 60.50 → 57.45 (−3.05). `ViOCRVQA`: P2b 84.68 → 76.01 (−8.67), P3 90.97 → 78.61 (−12.36). `ViInfographicVQA`: P1 65.05 → 63.47, P2b 71.83 → 69.13, P3 77.54 → 74.39. **Robustness check bỏ ViOCRVQA** (`ViInfographicVQA + ViTextVQA`, 100% câu hỏi gốc, `n = 210`, tính từ `ablation_by_domain.csv`, Clean → Mild → Severe NDCG@5): P1 46.60 → 44.80 → 37.10 (−9.50 pp, −20.4%); P2a 40.83 → 35.00 → 34.39 (−6.44, −15.8%); P2b 65.22 → 61.93 → 57.23 (−7.99, −12.3%); P3 69.02 → 70.23 → 65.92 (−3.10, −4.5%); F-Z 71.67 → 71.63 → 67.11; RRF-Fixed 70.10 → 70.86 → 67.38; RRF-Adaptive 68.16 → 69.18 → 65.02.
- **R:** ViTextVQA là scene text trong ảnh tự nhiên \cite{nguyen2025vitextvqa}; ViOCRVQA là bìa sách nhiều font \cite{pham2025viocrvqa}.
- **B:** P3 mất nhiều nhất trên `ViOCRVQA` (bìa 600×600 bị thu còn ~240 px ở Severe; truy vấn chứa nguyên tiêu đề nên nhánh text hưởng lợi khớp từ khóa, ¶3.3). Khi bỏ `ViOCRVQA`, khoảng cách `P3 − P2b` mở từ `+3.80` pp (Clean) lên `+8.69` pp (Severe), xác nhận kết luận RQ1 không phụ thuộc vào bước de-contextualization. `P2a` trên `ViOCRVQA Clean` chỉ 13.45 (11/105) → xem Phụ lục A #1.

### RQ2: Dấu thanh và ngôn ngữ

#### ¶6.4 Tước dấu là cú sốc lớn nhất với nhánh OCR (Tab. 4)
- **C:** Bỏ dấu khỏi text OCR sạch phía tài liệu gây sụt retrieval lớn hơn cả mức nhiễu Severe; cần chạy điều kiện tước dấu cả hai phía để tách *mất thông tin dấu* khỏi *lệch dấu truy vấn–tài liệu*.
- **E:** VI Test NDCG@5, Clean → Clean-NoDiacritics (tước dấu phía tài liệu). Nguồn P2b: BGE-M3 71.70 → 35.96 (−35.74 pp; R@1 63.49 → 28.89), BM25 74.03 → 45.19 (−28.84 pp; R@1 66.03 → 36.19). Nguồn P1: BGE-M3 43.91 → 33.27 (−10.64), BM25 53.95 → 42.00 (−11.95). So sánh: Severe làm P2b-BGE mất 8.21 pp → tước dấu phía tài liệu ≈ 4.4×.
- **R:** Đối chứng nội bộ: EN không đổi (BGE-M3 EN 81.54 ở cả hai điều kiện nguồn P1; BM25 EN 80.78) → thay đổi chỉ đến từ dấu tiếng Việt.
- **B:** **[RISK — Bắt buộc xử lý trước khi viết, Phụ lục A #2]** Ablation hiện tại chỉ tước dấu phía tài liệu (`strip_doc_diacritics=True`, truy vấn giữ dấu) → đo tác hại tổng hợp của "OCR mất dấu khi người dùng gõ có dấu" (cận trên), dễ bị reviewer phê bình là đo lệch chính tả query–doc hơn là mất thông tin từ vựng. **Bắt buộc chạy thêm `Clean-NoDiacritics-Both` (tước dấu cả query lẫn doc)** để báo song song hai con số trong Tab. 4: (i) *mất thông tin thuần túy* (`Both` vs `Clean`) và (ii) *phạt lệch dấu* (`Doc-Only` vs `Both`). P1 mất ít hơn P2b vì text Clean của P1 đã nhiều lỗi, không phải vì bền hơn.

#### ¶6.5 DER & BM25 vs BGE-M3 (Tab. 4, Fig. 4a — gộp gọn từ ¶6.5–6.6 để giữ ngân sách trang LNCS)
- **C:** Dưới suy giảm, `P2b` đổi dấu ít hơn `P1`/`P2a` 2–3.5×; trên cùng văn bản OCR tiếng Việt, lexical `BM25` ngang hoặc cao hơn dense `BGE-M3`.
- **E:** (1) DER toàn VI (so với output Clean cùng engine), Mild / Severe: P1 18.43% / 18.90% (`n = 791` ảnh; 1 ảnh ViTextVQA có OCR Clean rỗng bị bỏ qua), P2a 11.23% / 12.22% (`n = 792`), P2b 5.62% / 5.41% (`n = 792`). P1 Severe theo miền: ViOCRVQA 16.21%, ViInfographicVQA 21.88%, ViTextVQA 19.69%. (2) VI NDCG@5 BM25 vs BGE-M3 — nguồn P1: Clean 53.95 vs 43.91 (+10.04), Mild 53.11 vs 40.57 (+12.54), Severe 46.18 vs 33.13 (+13.05); nguồn P2b: Clean 74.03 vs 71.70 (+2.33), Mild 71.49 vs 68.52 (+2.97), Severe 66.43 vs 63.49 (+2.94); EN gần bằng nhau (P1: 80.78 vs 81.54).
- **R:** DER bổ sung kênh lỗi riêng của tiếng Việt ngoài OHRBench \cite{zhang2025ohrbench}; BM25 \cite{robertson2009bm25} vs BGE-M3 \cite{chen2024bgem3}.
- **B:** **[RISK]** CER của P2b vs Clean cao nhất ở Mild (36.81% vs P1 29.90%) do VLM đổi thứ tự/diễn đạt → DER thấp không đồng nghĩa với CER thấp. Chênh CER − CER-không-dấu chỉ 1.95 pp (P1 Severe) và 1.59 pp (P2b Severe). DER P1 trên ViOCRVQA giảm từ Mild 22.01% xuống Severe 16.21% vì ở Severe nhiều từ bị bỏ hẳn. Với BM25 ≥ BGE-M3: truy vấn `ViOCRVQA` chứa nguyên tiêu đề và `ViTextVQA` lọc bắt buộc có thực thể → ưu ái lexical; `[TODO]` tách số BM25 vs BGE-M3 khi bỏ `ViOCRVQA` (`n = 210`, Phụ lục A #4) để kiểm tra xem kết luận này còn giữ trên câu hỏi gốc không.

#### ¶6.7 EN vs VI cùng miền infographic: khoảng cách nền lớn, tương tác với nhiễu không có ý nghĩa (Tab. 5, Fig. 2b)
- **C:** VI thấp hơn EN ngay ở Clean, nhưng chưa có bằng chứng nhiễu hại VI hơn EN trên infographic.
- **E:** Clean NDCG@5 VI vs EN: P3 77.54 vs 93.31 (−15.77 pp), P1 65.05 vs 81.54 (−16.49), F-Z 76.98 vs 90.62. Relative drop Clean → Severe: P3 VI −4.06% vs EN −0.80%; P1 VI −2.43% vs EN −12.26%. Tương tác (VI drop − EN drop, n = 105 + 105): P3 +0.024 [−0.030, 0.077], p = 0.374; P1 −0.084 [−0.171, 0.0001], p = 0.054; P2a −0.086, p = 0.084; P2b +0.059, p = 0.110; RRF-Fixed −0.028, p = 0.396; RRF-Adaptive −0.017, p = 0.646.
- **R:** EN control lấy từ InfographicVQA \cite{mathew2022infographicvqa} qua ViDoRe \cite{faysse2025colpali}, cùng loại nội dung với ViInfographicVQA \cite{vandinh2026viinfographicvqa}.
- **B:** **[RISK]** Pool không cân (VI 192 ảnh / 42 distractor, EN 300 / 150) → VI dễ hơn về mặt pool, nên khoảng cách nền thực có thể còn lớn hơn. Câu hỏi hai bộ do hai nhóm khác nhau viết, không phải bản dịch song song. Kết quả "không có ý nghĩa" ≠ "không có tương tác" (power thấp với n = 105). Ngoại lệ: P2b VI Clean 71.83 > EN 66.90 và P2b EN Severe 70.05 > Clean (+4.7%) → khả năng do giới hạn 768 px/384 token (¶4.1 B), chưa kiểm chứng.

### RQ3: Fusion và lan truyền lỗi sang QA

#### ¶6.8 F-Z đạt điểm trung bình VI cao nhất ở mọi mức (Tab. 2)
- **C:** Fusion theo điểm (CombSUM) đạt điểm trung bình cao hơn mọi nhánh đơn và mọi biến thể RRF trên toàn VI Test; khi bỏ `ViOCRVQA`, lợi thế của `F-Z` thu hẹp lại.
- **E:** VI NDCG@5 Clean / Mild / Severe (`n = 315`): F-Z 78.91 / 79.15 / 74.10, F-MM 78.87 / 78.79 / 73.99, RRF-Fixed 77.58 / 77.26 / 71.68, P3 76.34 / 77.54 / 70.15. R@1 F-Z vs P3: 224 vs 216, 227 vs 218, 209 vs 194 (/315). F-Z Severe CI [69.64, 78.53] vs P3 [65.65, 74.93]. Theo miền Severe: ViOCRVQA F-Z 88.07 vs P3 78.61 (+9.46), ViTextVQA 60.73 vs 57.45 (+3.28). **Robustness check bỏ ViOCRVQA** (`n = 210` câu hỏi gốc, Severe): `F-Z` 67.11 vs `P3` 65.92 (`+1.19` pp), trong khi `RRF-Fixed` 67.38 nhỉnh hơn `F-Z` (`+0.27` pp).
- **R:** CombSUM \cite{fox1994combsum} vs RRF \cite{cormack2009rrf}: RRF chỉ dùng thứ hạng, CombSUM giữ biên độ điểm.
- **B:** **[RISK]** `significance_tests.csv` chưa có cặp `F-Z vs P3` hay `F-Z vs P2b` → chạy Phụ lục A #3 (tăng `m = 12 → 14` và cập nhật lại toàn bộ `p_holm` trong bài); nếu chưa chạy, chỉ viết "highest mean score" kèm 95% CI, không dùng "significantly". Phần lớn mức cộng hưởng `+3.95` pp của `F-Z` trên `P3` ở Severe đến từ `ViOCRVQA` (`+9.46` pp). Ngoại lệ: `ViInfographicVQA Severe` F-Z 73.49 < P3 74.39 < RRF-Fixed 75.23. Trên EN mọi fusion thấp hơn P3 (F-Z 90.62 / 90.68 / 87.05 vs P3 93.31 / 93.37 / 92.56) do tune chỉ trên VI Dev.

#### ¶6.9 RRF gần như suy biến về P3; RRF-Adaptive là kết quả âm (Fig. 3b, Tab. 2)
- **C:** RRF không khai thác được tính bổ trợ của P2b; trọng số theo độ nét ảnh còn làm tệ hơn fusion theo điểm.
- **E:** Dev curve (mean VI Dev NDCG@5 qua 3 mức) giảm đơn điệu theo `w_OCR`: 0.1 → 71.91, 0.2 → 71.81, 0.5 → 70.59, 0.8 → 69.04 → chọn `w_OCR = 0.1` (biên lưới). RRF-Fixed − P3 trên VI Test: +1.24 pp [−0.10, 2.66], p_holm = 0.278 (Clean); −0.29, p_holm = 0.694 (Mild); +1.53 [−0.26, 3.31], p_holm = 0.266 (Severe). RRF-Adaptive − F-MM: −2.56 [−4.19, −1.01], p_holm = 0.0112 (Clean); −3.08 [−4.97, −1.41], p_holm = 0.007 (Mild); −3.94 [−6.08, −1.94], p_holm = 0.0042 (Severe).
- **R:** RRF với `k = 60` \cite{cormack2009rrf} nén chênh lệch giữa các thứ hạng đầu (1/61 vs 1/62), nên với `w_OCR = 0.1` thứ tự gần như do P3 quyết định.
- **B:** Giải thích cơ chế (cần viết là giả thuyết có căn cứ): lưới Adaptive buộc `w_OCR ∈ [w_min ≥ 0.10, w_max ≥ 0.45]`, trong khi Dev curve cho thấy `w_OCR` càng lớn càng tệ → ảnh nét (q cao) bị đẩy trọng số OCR lên vùng xấu. `[TODO]` tính phân bố `q(d)` theo mức × miền từ `artifacts_cache/image_quality_{level}.json` để chứng minh. Optimum ở biên lưới 0.1 → `[TODO]` cân nhắc mở rộng lưới xuống 0.0/0.05 hoặc ghi rõ hạn chế. RRF-Adaptive vs P3 trên VI không khác biệt (p_holm ≥ 0.316); trên EN thua P3 có ý nghĩa (NDCG@5 Clean −7.86, p_holm = 0.0066).

#### ¶6.10 Bằng chứng bổ trợ giữa P2b và P3 *(ứng viên rút gọn còn 2–3 câu trong ¶6.8 hoặc đẩy bảng chi tiết xuống Phụ lục/repo nếu vượt 15 trang)*
- **C:** P2b đúng ở một phần truy vấn mà P1, P2a, P3 cùng trượt, nên fusion theo điểm có dư địa.
- **E:** Trong 30 truy vấn VI Test Severe mà P1, P2a, P3 cùng trượt top-1 (`results/error_cases_30.csv`, xếp theo DER trang của P1): P2b đúng top-1 9/30, RRF-Fixed khôi phục 2/30. Phân bố miền: 20 ViTextVQA, 7 ViInfographicVQA, 3 ViOCRVQA.
- **R:** Lý do F-Z/F-MM > RRF-Fixed ở ¶6.8–6.9.
- **B:** **[RISK]** 30 ca này KHÔNG phải mẫu ngẫu nhiên: script sắp xếp theo tên nhãn rồi cắt 30 → chỉ lấy nhãn `all_retrievers_failed_severe_noise`; tổng số ca "cùng trượt" chưa biết. Cột `manual_verified_category` trống → không viết "error taxonomy" nếu chưa gán nhãn tay. `[TODO]` xuất đủ bảng chéo P2b-đúng/P3-đúng trên toàn 315 truy vấn Severe.

#### ¶6.11 End-to-end QA: ANLS theo sát chất lượng retrieval (Tab. 2, cột ANLS)
- **C:** Thứ hạng ANLS lặp lại thứ hạng retrieval; Severe hại QA nhiều hơn hại retrieval.
- **E:** VI ANLS (n = 315, native) Clean / Mild / Severe: P1 18.68 / 16.92 / 12.83; P2b 32.45 / 30.00 / 23.67; P3 44.24 / 43.60 / 32.65; F-Z 45.31 / 44.66 / 33.51; RRF-Adaptive 44.76 / 43.19 / 30.41. Gold trong top-3: P3 251 → 232/315 (−6.03 pp), nhưng ANLS P3 giảm 11.59 pp → generator cũng đọc kém hơn trên ảnh suy giảm.
- **R:** ANLS τ = 0.5 \cite{biten2019stvqa}; generator \cite{bai2025qwen25vl}.
- **B:** Chênh F-Z vs P3 về ANLS chỉ 0.86–1.07 pp, chưa có kiểm định → `[TODO]` paired bootstrap trên `artifacts_cache/qa_outputs_open/*.jsonl` hoặc viết "tương đương". ANLS so với 1 đáp án duy nhất, đáp án ViTextVQA có token hóa lạ (vd. "0931 . 799 . 935"). Hàng EN trong CSV có ANLS = 0.0 do không có đáp án → loại khỏi mọi bảng/hình.

#### ¶6.12 Lan truyền lỗi OCR sang generation: native text vs image (Severe)
- **C:** Cùng top-3 trang, đưa ảnh thay cho text OCR làm ANLS tăng ~6 pp → một phần lỗi QA của nhánh OCR nằm ở khâu đọc, không ở khâu retrieval.
- **E:** VI Severe, gold-in-top-3 không đổi: P1 104/315 cả hai chế độ, ANLS 12.83 → 18.93 (+6.10); P2b 206/315, ANLS 23.67 → 29.44 (+5.77). Kiểm tra nhất quán: P3, F-Z, RRF-Adaptive giống hệt nhau ở hai chế độ (32.65, 33.51, 30.41). Phần còn lại giữa P2b-image (29.44) và P3 (32.65) đi cùng chênh lệch retrieval (206 vs 232 gold-in-top-3).
- **R:** Định lượng hóa luận điểm "OCR hinders RAG" của OHRBench \cite{zhang2025ohrbench} ở tầng generation cho tiếng Việt.
- **B:** Chỉ chạy ở Severe; text bị cắt 2,500 ký tự/tài liệu (có thể mất đáp án, đặc biệt infographic dài); không có kiểm định; generator cùng họ Qwen2.5-VL với P3.

#### ¶6.13 Chi phí hệ thống (Tab. 6, Fig. 4b)
- **C:** P3 vừa chính xác nhất trong nhánh đơn vừa index nhanh nhất; đổi lại latency truy vấn cao hơn ~5×.
- **E:** Indexing (s/ảnh, TB 3 mức): P1 4.24, P2a 1.75, P2b 2.62, P3 0.38. Retrieval latency (ms/truy vấn): P1 2.40, P2a 2.44, P2b 2.32, P3 12.79. Peak VRAM khi index P3: 2,956.5 MB. Gen latency TB (native): text-context P1 627.8 ms, P2b 415.5 ms; image-context P3 895.1 ms, RRF-Adaptive 946.2 ms.
- **R:** Multi-vector MaxSim tốn hơn single-vector cosine (ColBERT/ColPali \cite{faysse2025colpali}).
- **B:** **[RISK]** Hàng fusion KHÔNG đo trực tiếp: indexing = P2b + P3 (3.00), latency = 2.32 + 12.79 + 0.5 ms hằng số cộng thêm trong code → ghi rõ là ước lượng. VRAM chỉ đo cho P3 (P2b dùng Qwen2.5-VL 4-bit nhưng không log VRAM) → để "--". `avg_gen_latency_ms` trong `system_cost_latency.csv` lấy trung bình không trọng số qua 6 nhóm `(level, language)` (gồm cả EN; riêng VI native: P1 500.5 ms, P2b 471.8 ms, P3 1,094.6 ms, F-Z 1,103.7 ms, RRF-Adaptive 1,136.4 ms) và `F-Z` hiện chưa có hàng trong Tab. 6 → `[TODO]` bổ sung hàng `F-Z` và đồng bộ phạm vi VI/all trong `analyze_results.py`. Thời gian P1 phụ thuộc cấu hình Paddle GPU trên Windows; P2b là thời gian chia đều theo batch 4; tất cả là exhaustive search trên pool ≤ 300, không phải ANN.

#### ¶6.14 Worked example (Fig. 5)
- **C:** Một truy vấn thật minh họa đủ chuỗi: ảnh Clean/Severe → text OCR mất dấu → thứ hạng P1/P2b/P3/F-Z → câu trả lời.
- **E:** `[TODO]` chọn 1 truy vấn VI Severe có P1 trượt, P2b hoặc P3 đúng, F-Z đúng; in excerpt OCR Clean vs Severe của P1 và P2b, DER trang, rank gold ở từng nhánh, câu trả lời Qwen2.5-VL ở 2 chế độ. Ứng viên từ `error_cases_30.csv` có P2b đúng: `vitextvqa_004`, `vitextvqa_078` (RRF-Fixed cũng đúng), `viocrvqa_109`.
- **R:** Đáp ứng yêu cầu "concrete scenario" của reviewer.
- **B:** Case minh họa không phải bằng chứng thống kê; ghi rõ cách chọn case.

---

## 7. Limitations

### ¶7.1 Suy giảm tổng hợp, 1 seed
- **C:** Kết luận về độ bền giới hạn trong mô hình suy giảm tổng hợp đã mô tả.
- **E:** 1 seed (42); seeds 102/202 chưa chạy retrieval; không có tập ảnh chụp thật (MC-OCR 2021 \cite{vu2021mcocr} bị bỏ qua vì thiếu dữ liệu chính thức).
- **R:** Hướng mở rộng: real-capture subset theo MC-OCR \cite{vu2021mcocr}.
- **B:** Không đưa ra khẳng định về ảnh chụp thật.

### ¶7.2 Quy mô và cân bằng pool
- **C:** Quy mô vừa đủ cho CI ±4–5 pp trên VI, nhưng chưa cân giữa các miền.
- **E:** 315 truy vấn Test VI (độ rộng 95% CI của NDCG@5: 8.08–9.75 pp), 105 truy vấn ở `vi_infographic` (độ rộng CI: 13.64–16.54 pp); pool 192 vs 300.
- **R:** ViDoRe dùng pool cỡ tương tự cho từng task \cite{faysse2025colpali} `[kiểm tra lại]`.
- **B:** Kết quả theo miền nên viết là xu hướng trừ khi có kiểm định riêng.

### ¶7.3 Đánh giá QA
- **C:** QA chỉ đo bằng ANLS với 1 generator mở cùng họ backbone với P2b/P3.
- **E:** Không có LLM judge, không có chấm người, không có Cohen's κ; EN không có đáp án.
- **R:** \cite{biten2019stvqa}; khóa `cohen1960kappa` chỉ cite nếu thực sự chạy κ, nếu không thì xóa khỏi `references.bib`.
- **B:** Không suy kết luận về chất lượng câu trả lời ngoài ANLS.

### ¶7.4 Cấu hình baseline
- **C:** Một số baseline có thể bị yếu do cấu hình.
- **E:** P2a: RapidOCR `lang=["vi"]` chưa xác minh; P2b: 768 px / 384 token; tước dấu chỉ phía tài liệu; GT-OCR upper bound (`gt_ocr_upper_bound_bm25 = 1.0`) chỉ có trên ViOCRVQA và tầm thường vì `gt_ocr_text` chứa chính tiêu đề đã chèn vào truy vấn.
- **R:** \cite{livathinos2024docling}, \cite{bai2025qwen25vl}.
- **B:** Không báo GT-OCR upper bound như một cận trên; nếu nhắc, gọi là sanity check tính duy nhất của tiêu đề.

---

## 8. Conclusion

### ¶8.1
- **C:** Trên ảnh chứa chữ tiếng Việt suy giảm, **OCR-free visual retrieval** (`P3`) vượt các nhánh OCR cổ điển và mở rộng khoảng cách trước VLM-OCR (`P2b`) dưới nhiễu; **training-free fusion** theo Z-score (`F-Z`) đạt điểm trung bình cao nhất, còn mất dấu thanh là điểm gãy lớn nhất của nhánh OCR.
- **E:** P3 76.34 → 70.15, F-Z 78.91 → 74.10 (VI NDCG@5, Clean → Severe; bỏ ViOCRVQA: P3 69.02 → 65.92, F-Z 71.67 → 67.11); tước dấu phía tài liệu làm P2b mất 35.74 pp (bổ sung đối chiếu tước dấu hai phía); RRF-Adaptive thua F-MM 2.56–3.94 pp (`p_holm ≤ 0.0112`).
- **R:** Mở rộng hướng ColPali/ViDoRe \cite{faysse2025colpali} và OHRBench \cite{zhang2025ohrbench} sang tiếng Việt.
- **B:** Kèm 1 câu giới hạn (synthetic, 1 seed, ANLS-only) thay cho câu kết lạc quan.

---

## Phụ lục A. Checklist `[TODO]` trước khi viết prose (xếp lại theo rủi ro phản biện)

1. **[BẮT BUỘC — Rủi ro #1] Xác minh Docling/RapidOCR tiếng Việt (`P2a`):** Kiểm tra trực tiếp `artifacts_cache/md_p2/clean/viocrvqa_*.json` + log/version Docling trên máy GPU xem `RapidOcrOptions(lang=["vi"])` có fallback về `ch_PP-OCRv4` không (làm `P2a` chỉ đạt 13.45 ở `ViOCRVQA Clean`). Nếu fallback: chạy lại `P2a` với `rec_model_path` Latin/VI (hoặc EasyOCR `lang=["vi"]`), **hoặc** đổi cách diễn giải `P2a` thành *"Docling (default RapidOCR)"* và không gom `P2a` vào kết luận về OCR có hỗ trợ tiếng Việt. Đồng thời xác minh `augraphy` có/không khi sinh ảnh Package B.
2. **[BẮT BUỘC — Rủi ro #2] Chạy ablation tước dấu cả hai phía (`Clean-NoDiacritics-Both`):** Thêm tùy chọn `strip_query_diacritics=True` vào `b0_bm25_and_ablations.py` và chạy trên cache Clean của `P1` & `P2b` (cả BM25 lẫn BGE-M3) để tách *mất thông tin từ vựng* khỏi *lệch dấu truy vấn–tài liệu* trong Tab. 4 và `¶6.4`.
3. **[BẮT BUỘC — Đồng bộ thống kê] Cập nhật `analyze_results.py` & chạy lại trên `artifacts_cache/`:**
   - Thêm cặp `("combsum_zscore", "p3")` và `("combsum_zscore", "p2b")` vào `pairs` → `m` tăng từ `12 → 14` cặp/họ (`144 → 168` kiểm định) → **cập nhật lại toàn bộ `p_holm` ở `¶6.1–6.9`** cho nhất quán một bảng duy nhất.
   - Đổi `num_resamples = 3000 → 5000` cho toàn bộ 95% CI để khớp 100% `configs/experiment.yaml` (`5,000`).
   - Bổ sung hàng `combsum_zscore` vào `system_cost_latency.csv` và đồng bộ phạm vi `avg_gen_latency_ms` (VI-only vs All).
4. **[BẮT BUỘC — Robustness check] Tách kết quả bỏ `ViOCRVQA` (`n = 210` câu hỏi gốc):** Phần retrieval chính đã tính xong ở `¶6.3` & `¶6.8`; chạy bổ sung trên `artifacts_cache/` cho `BM25 vs BGE-M3` (kiểm chứng `¶6.5`), `Clean-NoDiacritics`, và `ANLS` bỏ `ViOCRVQA`.
5. **Xuất các file metadata còn thiếu từ `artifacts_cache/`:** (i) đọc `p4_tuned_params_dev.json` (trọng số F-MM, F-Z, `w_min/w_max`) cho `¶4.4`; (ii) thống kê phân bố `q(d)` từ `image_quality_*.json` theo mức × miền cho `¶6.9`; (iii) xuất bảng chéo 2×2 `P2b-đúng × P3-đúng` trên đủ 315 truy vấn Severe (thay vì lát cắt 30 ca thiên lệch ở `¶6.10`).
6. **Cập nhật toàn bộ hình vẽ vừa khít LNCS `12.2 cm` (`figsize ≈ (7.2, 3.0)`):** Vẽ lại Fig. 1 (1,092 ảnh / 600 QA, `ViDoRe InfoVQA`, `ColQwen2.5`, `Qwen2.5-VL-3B`, gộp `P2b + P3`, bỏ `"Ours"`, bỏ nhãn DPI); thêm `F-Z` vào Fig. 2–4; sửa legend Fig. 2b (`ViInfographicVQA`); chọn lại case cho Fig. 5 (`--qid`).
7. **Hoàn thiện 6 bảng LaTeX trong `paper/tables/`:** Tạo Tab. 1 (dataset) và Tab. 4 (diacritic diagnostics gồm cả Doc-Only & Both-Stripped); cập nhật `PIPELINE_DISPLAY` theo mục `0.1` trong `export_latex_tables.py`; kiểm tra 0 tràn lề `12.2 cm`.
8. **Audit & trích dẫn:** Chấm `viocrvqa_manual_audit_100.csv` (hoặc bỏ mọi tuyên bố đã chấm tay); tra cứu xác thực và bổ sung các mục `[BIB-MISSING]` ở Phụ lục B vào `references.bib`; xóa `cohen1960kappa` nếu không dùng.
9. **(Tùy chọn nếu có thời gian)** Paired bootstrap cho `ANLS` trên `artifacts_cache/qa_outputs_open/*.jsonl`.
10. **Cài đặt template chính thức Springer LNCS (`llncs.cls`, `splncs04.bst`):** Điền thông tin tác giả đầy đủ (họ tên, đơn vị kèm địa chỉ, email — **single-blind**), kiểm tra tổng số trang đạt **12–15 trang** (0 `Overfull \hbox`), mọi Fig./Tab. đều có `\ref{}` và 100% hình vẽ lập trình (không dùng ảnh AI-generated).

## Phụ lục B. Trích dẫn

- **Đã có trong `references.bib` và dùng ở dàn ý:** pham2025viocrvqa, nguyen2025vitextvqa, vandinh2026viinfographicvqa, vu2021mcocr, doan2024vintern, faysse2025colpali, mace2025vidorev2, yu2025visrag, zhang2025ohrbench, mathew2021docvqa, mathew2022infographicvqa, biten2019stvqa, bai2025qwen25vl, livathinos2024docling, chen2024bgem3, dettmers2023qlora, cormack2009rrf, fox1994combsum, robertson2009bm25, holm1979simple, lewis2020rag.
- **Có trong bib nhưng không nên cite nếu không chạy:** cohen1960kappa.
- **[BIB-MISSING], phải tra nguồn gốc trước khi thêm:** PP-OCR / PaddleOCR (Du et al., arXiv:2009.09941); ColBERT (Khattab & Zaharia, SIGIR 2020); Z-score normalization cho fusion (Montague & Aslam, CIKM 2001); Variance of Laplacian (Pech-Pacheco et al., ICPR 2000); Bootstrap (Efron & Tibshirani, 1993); underthesea, RapidOCR (software citation); Augraphy (chỉ khi thật sự dùng).

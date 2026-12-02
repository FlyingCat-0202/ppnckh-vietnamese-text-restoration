# 02. Hệ Thống Hóa Các Phương Pháp Nổi Tiếng & Kiến Trúc Đề Xuất

> Bạn đã tự nghĩ ra một hướng đi **rất đúng đắn và có giá trị thực tế cao**: *Sinh ứng viên dựa trên vị trí phím xung quanh và quy tắc Telex (`bò` ↔ `bof` → gõ nhầm `bod` do `d` cạnh `f`)*. Trong giới nghiên cứu NLP, hướng này thuộc nhóm **Confusion-Set / Noisy-Channel Candidate Generation**.
>
> Dưới đây là bức tranh đầy đủ **6 nhóm phương pháp nổi tiếng nhất** trong nghiên cứu & công nghiệp (Grammarly, Google Gboard, CSC/GEC, LLM/SLM), kèm **kiến trúc lai 2 tầng đề xuất** kết hợp chúng để bài NCKH của bạn vừa **nhanh (< 30 ms)**, vừa **có đóng góp khoa học mới rõ ràng**.

---

## 1. Sáu phương pháp nổi tiếng trong sửa lỗi & chuẩn hóa văn bản bằng SLM/LLM

### Phương pháp 1: Mô hình Kênh Nhiễu + Sinh Ứng Viên Không Gian Phím (Noisy Channel + Telex/QWERTY Confusion Set)
* **Ý tưởng bạn đã nêu (và cách nâng tầm thành công thức toán học chuẩn bài báo):**
  Thay vì bruteforce mù quáng, ta mô hình hóa bài toán theo **Định lý Bayes (Noisy Channel Model)**:
  $$\hat{y}_i = \arg\max_{y \in \mathcal{C}(x_i)} \Big[ \underbrace{\alpha \log P_{\text{LM}}(y \mid c_{\text{left}}, c_{\text{right}})}_{\text{Độ hợp ngữ cảnh (SLM)}} + \underbrace{\beta \log P_{\text{err}}(x_i \mid y)}_{\text{Xác suất gõ nhầm phím/Telex/Teencode}} \Big]$$
* **Đóng góp kỹ thuật đặc thù cho tiếng Việt — Reverse-Telex Transformation:**
  * Xây dựng hàm song ánh xấp xỉ $\text{ToTelex}(y)$ đưa mỗi âm tiết tiếng Việt chuẩn về các chuỗi phím Telex có thể (ví dụ `bò` → `{bof}`, `được` → `{dduowcj, duowcj, dduowjc}`, `người` → `{nguwowif, nguowif, nguoiwf}`).
  * Khi nhận một token nghi lỗi $x_i$ (như `bod`, `hcoj`, `tieengd`), ta tính khoảng cách chỉnh sửa có trọng số theo **tọa độ 2D trên bàn phím QWERTY** ($d_{\text{QWERTY}}(k_1, k_2) = \sqrt{(r_1-r_2)^2 + (c_1-c_2)^2}$) **trong không gian chuỗi phím Telex**, thay vì không gian ký tự Unicode!
  * Dùng cấu trúc **SymSpell / BK-Tree / Telex Index** để tìm tập ứng viên $\mathcal{C}(x_i)$ kích thước nhỏ ($K \le 15$) chỉ trong **< 0.5 ms** (không cần bruteforce toàn từ điển!).
* **Ưu điểm:** Tốc độ cực nhanh, giải thích được (interpretable), xử lý xuất sắc lỗi trượt phím Telex mà cả GPT-4 đôi khi vẫn đoán sai!
* **Nhược điểm nếu đứng một mình:** Không xử lý được lỗi ghép/tách nhiều từ dài hoặc biến đổi cú pháp phức tạp.

---

### Phương pháp 2: Detector–Corrector / Soft-Masked BERT (Zhang et al., ACL 2020)
* **Cơ chế hoạt động:** Gồm 2 mạng nối tiếp:
  1. **Detector Network** (BiGRU hoặc 2 lớp Transformer nhẹ): Dự đoán xác suất sai $p_i \in [0, 1]$ cho từng token $x_i$.
  2. **Soft-Masking Layer:** Trộn vector nhúng gốc với vector `[MASK]` theo tỷ lệ $p_i$:
     $$e'_i = p_i \cdot e_{\text{[MASK]}} + (1 - p_i) \cdot e_i$$
  3. **Corrector Network (BamiBERT):** Dự đoán token đúng dựa trên chuỗi đã được soft-mask.
* **Tại sao rất nổi tiếng:** Giải quyết dứt điểm bệnh **"sửa quá tay" (over-correction)** — những từ đúng ($p_i \approx 0$) gần như không bao giờ bị sửa bậy, cực an toàn với tên riêng, từ lóng và tiếng Anh chen lẫn!

---

### Phương pháp 3: Seq2Edit / GECToR (Omelianchuk et al., BEA 2020 — Kiến trúc cốt lõi của Grammarly!)
* **Cơ chế hoạt động:** Thay vì sinh lại cả câu từ trái sang phải như Seq2Seq (chậm $O(L)$ lần gọi Decoder), GECToR biến bài toán sửa văn bản thành **gán nhãn chuỗi (Sequence Tagging)** chạy **song song toàn câu trong 1 lần forward pass duy nhất**!
* Với mỗi token $x_i$, Encoder (ví dụ **BamiBERT**) dự đoán một nhãn chỉnh sửa (Edit Tag):
  * `$KEEP`: Giữ nguyên (chiếm ~85–95% token trong câu thật!).
  * `$REPLACE_không`, `$REPLACE_được`, `$REPLACE_bò`... (hoặc thay bằng chỉ số ứng viên trong Top-K của bộ Telex/QWERTY!).
  * `$APPEND_...`, `$DELETE`, `$MERGE_NEXT`, `$SPLIT_...`
  * `$RESTORE_TONE_HUYEN / SAC / HOI / NGA / NANG` (cực kỳ hợp cho tiếng Việt — chỉ cần ~70 nhãn biến đổi dấu & nguyên âm là phủ được hàng ngàn âm tiết!).
* **Ưu điểm:** **Nhanh gấp 10×–30× Seq2Seq** (~10–25 ms trên CPU/ONNX!), gần như **không bao giờ bịa chuyện (hallucination)**, có thể chạy lặp 2 vòng (iterative refinement) nếu còn lỗi phức tạp.
* **Nhược điểm:** Bộ nhãn thay thế cố định khó phủ hết các teencode mới nổi nếu không kết hợp với Candidate Generator hoặc Tầng 2.

---

### Phương pháp 4: Copy-Augmented Seq2Seq & Prompt Lookup Decoding (PLD) — Cách các LLM/SLM tăng tốc gấp 3×–5×
* **Insight quan trọng của bài toán sửa lỗi:** Trong 1 câu 20 từ người dùng gõ, thường có **17–19 từ đã ĐÚNG SẴN**, chỉ 1–3 từ bị lỗi! Seq2Seq thông thường cực kỳ lãng phí khi phải đoán lại từng từ đúng một.
* **Prompt Lookup Decoding (Saxena, 2023) / Self-Speculative Editing:**
  * Trong lúc SLM Decoder (như `Qwen2.5-0.5B` hoặc `BARTpho`) giải mã, hệ thống **mượn trực tiếp các đoạn $n$-gram từ chính câu input** làm token nháp (draft tokens) và cho SLM **kiểm duyệt song song 5–8 token cùng lúc trong 1 forward pass**!
  * Nếu đúng (chiếm >85% câu), chấp nhận ngay cả cụm — **tăng tốc 3×–5× với độ chính xác toán học giữ nguyên 100%**!
* **Constrained / Trie-Guided Decoding:**
  * Khi giải mã đến token bị nghi lỗi, chỉ cho phép phân phối xác suất softmax tập trung vào **tập ứng viên hợp lệ $\mathcal{C}(x_i)$** (từ kênh Telex + QWERTY + Teencode + từ điển tiếng Việt) → vừa loại bỏ hallucination, vừa giúp mô hình nhỏ 100M thông minh ngang mô hình lớn hơn nhiều lần!

---

### Phương pháp 5: Knowledge Distillation từ LLM lớn + Synthetic Noise Engine (Teacher–Student)
* **Cách các hãng lớn xây SLM giá rẻ mà thông minh như LLM:**
  1. Dùng LLM mạnh (Gemini / GPT / Qwen-72B) đóng vai **Teacher** để:
     * Sinh cặp dữ liệu chat xã giao tự nhiên + gắn nhãn giải thích lỗi (`teencode`, `telex_typo`, `missing_diacritic`, `keep_slang`).
     * Chạy chuẩn hóa trên tập dữ liệu mạng xã hội chưa có nhãn (pseudo-labeling) rồi lọc chất lượng (data filtering).
  2. Kết hợp với **Bộ mô phỏng nhiễu Telex + QWERTY vật lý** (tạo vô hạn mẫu lỗi `bod`→`bò`, `dduowck`→`được`, `hcoj`→`học` từ corpus hội thoại sạch).
  3. Huấn luyện (Fine-tune / Distill) sang mô hình **Student nhỏ (50M–120M)** + nén **INT8/FP16 ONNX Runtime / CTranslate2** để chạy mượt trên máy cá nhân / extension trình duyệt.

---

### Phương pháp 6: Điều khiển phong cách bằng Control Token (`<formal>` vs `<casual>`)
* Để giải quyết mâu thuẫn giữa **sửa lỗi gõ** và **giữ văn phong chat tự nhiên**, thêm 1 token điều khiển ở đầu câu:
  * `<mode:casual> hom nay t di an phor bod voi mn` → `hôm nay t đi ăn phở bò với mn` *(chỉ khôi phục dấu & sửa lỗi gõ phím/Telex `phor`, `bod`; giữ nguyên đại từ/viết tắt cố ý `t`, `mn`)*.
  * `<mode:formal> hom nay t di an phor bod voi mn` → `Hôm nay tôi đi ăn phở bò với mọi người.` *(chuẩn hóa đầy đủ cho văn bản trang trọng hoặc đầu vào hệ thống NLP)*.
* **Điểm cộng cực lớn khi bảo vệ hội đồng NCKH:** Thể hiện tư duy sản phẩm thực tế giống Grammarly (có tone/mode), giải quyết trực tiếp bài toán thực tế của người Việt!

---

## 2. Kiến Trúc Đề Xuất Cho Đề Tài: **ViTelex-SLM (Two-Stage Cascade Hybrid Architecture)**

Thay vì dùng 1 mô hình cồng kềnh cho mọi câu, ta thiết kế **kiến trúc lai 2 tầng (Fast Path + Slow Path)** giúp đạt đồng thời **độ trễ siêu thấp (< 20 ms trung bình)** và **độ chính xác cao trên cả Telex, QWERTY lẫn Teencode**:

```mermaid
flowchart TD
    IN["Đầu vào người dùng đang gõ + Mode (casual / formal)"] --> S0["Tầng 0: Span Guard & Tokenizer<br/>Bảo vệ URL, @mention, số, code, từ tiếng Anh hợp lệ"]
    S0 --> S1A["Kênh Sinh Ứng Viên Đa Kênh (< 1ms)<br/>1. Reverse-Telex + Khoảng cách phím QWERTY 2D<br/>2. Khôi phục dấu & nhầm lẫn ngữ âm (s/x, tr/ch, hỏi/ngã)<br/>3. Từ điển Teencode đa nghĩa theo Mode"]
    S1A --> S1B["Tầng 1 (Fast Path): BamiBERT Detector & Contextual Reranker<br/>- Phát hiện token nghi lỗi (Confidence Gate)<br/>- Chấm điểm Noisy Channel: alpha*log P_LM + beta*log P_err<br/>- Tốc độ: ~10-20ms (ONNX INT8)"]
    S1B --> DEC{"Câu đã sạch &<br/>độ tự tin >= tau?<br/>(Chiếm ~85% câu thực tế)"}
    DEC -- "Có (Fast Path)" --> OUT["Trả kết quả ngay + Highlight vị trí sửa<br/>(Latency ~12-25ms)"]
    DEC -- "Không (Nhiều teencode ghép /<br/>mất dấu nặng / thiếu tự tin)" --> S2["Tầng 2 (Slow Path - Span Only)<br/>SLM Distilled (BARTpho-syllable / Qwen2.5-0.5B LoRA)<br/>+ Constrained Decoding + Prompt Lookup Decoding"]
    S2 --> OUT
```

### Tại sao kiến trúc này là "vũ khí ăn điểm" cho bài nghiên cứu khoa học?
1. **Có tính mới rõ ràng (Novelty):**
   * Kết hợp **Reverse-Telex Keystroke-Space Modeling** (đặc thù tiếng Việt) vào giai đoạn Candidate Generation & Constrained Scoring — điều mà các phương pháp quốc tế gốc tiếng Anh/Trung chưa mô hình hóa.
   * Sử dụng **BamiBERT (2026)** kết hợp cơ chế **Cascade Fast/Slow Routing** và **Chế độ điều khiển phong cách (`casual`/`formal`)** để giải bài toán đánh đổi Accuracy–Latency cho văn bản hội thoại tiếng Việt.
2. **Kiểm chứng định lượng được từng mảnh ghép (Ablation Study cực đẹp):**
   * Có thể bật/tắt từng thành phần (Bỏ Reverse-Telex? Bỏ QWERTY weight? Bỏ Confidence Gate? Chỉ dùng Fast Path vs Full Cascade?) để chứng minh bằng số liệu đóng góp thực sự của từng ý tưởng!
3. **Khả thi 100% trên phần cứng hiện có (RTX 4050 6GB VRAM):**
   * Không cần cụm A100 đắt đỏ: toàn bộ hệ thống (BamiBERT 102M + BARTpho-syllable 115M LoRA/FP16 + ONNX INT8) đều huấn luyện và đo benchmark trực tiếp được ngay trên laptop của bạn!

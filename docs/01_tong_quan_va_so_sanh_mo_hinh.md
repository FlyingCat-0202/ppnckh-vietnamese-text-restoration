# 01. Tổng Quan & So Sánh Các Mô Hình Tiếng Việt Hiện Có

> Tài liệu này giúp giải đáp câu hỏi cốt lõi của đề tài: **Giữa PhoBERT, BamiBERT ("Bánh Mì BERT"), nrl-ai Nôm và các SLM/Seq2Seq khác thì mô hình nào tốt cho vai trò nào, và tại sao tất cả chúng đều yếu khi gặp tin nhắn xã giao hàng ngày?**

---

## 1. Đính chính tên gọi & bản chất kỹ thuật của 3 mô hình bạn tìm thấy

### 1.1. PhoBERT (`vinai/phobert-base-v2`, ~135M tham số)
* **Bản chất:** Encoder-only Masked Language Model (kiến trúc RoBERTa), tiền huấn luyện chủ yếu trên Wikipedia + báo chí/văn bản chính thống tiếng Việt (~140GB ở bản v2).
* **Điểm mạnh:** Hiểu ngữ cảnh văn bản trang trọng khá tốt, cộng đồng nghiên cứu Việt Nam trích dẫn rộng rãi (rất cần làm baseline trong bài báo NCKH).
* **Điểm yếu chí mạng với bài toán của bạn:**
  1. **Phụ thuộc bộ tách từ ngoài (`VnCoreNLP` / `pyvi`)** để ghép từ kiểu `sinh_viên`, `học_tập`. Khi người dùng gõ sai (`hcoj tap`, `bod`, `ko bt`), bộ tách từ **vỡ hoàn toàn** trước khi văn bản kịp vào mô hình!
  2. **Độ dài ngữ cảnh ngắn:** Tối đa chỉ **256 token**.
  3. **Không tự sinh sửa đổi 1-sang-N:** Vì là Encoder MLM 1-1 nên không tự mở rộng được kiểu `ntn` → `như thế nào`, `mn` → `mọi người`, `k` → `không`.

### 1.2. BamiBERT — tên chính xác là `Qualcomm-AI-Research/BamiBERT` (~102M tham số, arXiv:2607.02259)
> *(Nhiều người đọc lái là "Bánh Mì BERT" cho dễ nhớ, tên giấy báo là **BamiBERT: A New BERT-based Language Model for Vietnamese**, nhóm Qualcomm AI Research & Virginia Tech, 2026).*

* **Bản chất:** Encoder-only kiểu BERT/RoBERTa (12 lớp Transformer), tiền huấn luyện từ đầu trên **129 GB** ngữ liệu tiếng Việt đa miền.
* **Tại sao BamiBERT vượt trội PhoBERT để làm xương sống (Backbone) cho SLM của bạn?**
  1. **KHÔNG cần bộ tách từ ngoài:** Chạy trực tiếp trên văn bản thô (raw text) bằng **Byte-level BPE 20K vocab** — cực kỳ bền vững trước ký tự lạ, teencode, từ sai chính tả OOV.
  2. **Ngữ cảnh dài gấp 8 lần PhoBERT:** Hỗ trợ tới **2.048 token** (rất hữu ích khi giữ lịch sử nhiều câu chat để hiểu ngữ cảnh đại từ `t`, `m`, `nó`, `bt`).
  3. **Nhẹ hơn PhoBERT (~102M vs ~135M):** Nhờ bộ từ vựng gọn 20K, tỷ lệ tham số tập trung vào các tầng Transformer cao hơn, tốc độ suy luận nhanh hơn và dễ nén INT8/ONNX.
* **Hạn chế hiện tại:** BamiBERT mới là **Encoder tiền huấn luyện (MLM)**, **chưa phải mô hình sửa lỗi đầu-cuối (end-to-end corrector)**. Nếu mang BamiBERT gốc đi chấm lỗi chat ngay mà không bọc vào kiến trúc *Detector–Corrector*, *Seq2Edit* hay *Candidate Reranker* + fine-tune trên dữ liệu chat thì nó sẽ không biết xử lý teencode/lỗi Telex.

### 1.3. nrl-ai Nôm (`nrl-ai/nom-vn`: `vn-spell-correction-small` & `vn-spell-correction-base`)
* **Bản chất:** Bộ công cụ mã nguồn mở tiếng Việt (Neural Research Lab), cung cấp 2 mô hình Seq2Seq đã fine-tune sẵn cho bài toán thêm dấu & sửa lỗi chính tả:
  * `nrl-ai/vn-spell-correction-small`: dựa trên **BARTpho-syllable (~115M tham số, ~530MB)** — nhanh gấp ~3× bản base.
  * `nrl-ai/vn-spell-correction-base`: dựa trên **ViT5-base (~220M tham số, ~900MB)** — độ chính xác cao hơn (~98.3% trên dữ liệu nhẹ, ~89.5% trên OOD).
* **Điểm mạnh:** Chạy được ngay (out-of-the-box) cho văn bản thiếu dấu, lỗi OCR (`o↔0`, `l↔1`, `m↔rn`), lỗi gõ thông thường trên văn bản hành chính/báo chí.
* **Điểm yếu với bài toán "Grammarly cho tin nhắn xã giao tiếng Việt":**
  1. **Độ trễ Autoregressive cao:** Bản base mất **~150–250 ms/câu trên GPU mạnh** và **~360–380 ms/câu trên CPU 8 nhân** vì phải sinh từng token một theo kiểu Seq2Seq (bản small nhanh hơn ~3× nhưng vẫn tốn $O(L)$ bước giải mã). Khi người dùng đang gõ liên tục, độ trễ này gây giật lag hoặc tốn tài nguyên.
  2. **Lệch miền dữ liệu (Domain Shift):** Dữ liệu huấn luyện thiên về tài liệu, báo chí, OCR, lỗi nhân tạo đơn giản; khi gặp **teencode đa nghĩa** (`bt` = *biết* hay *bình thường* hay *bài tập*?; `hok` = *không* hay *học*?), tiếng lóng Gen-Z (`vãi`, `oke`, `xỉu`, `overthinking`, `flex`), hay viết tắt ghép (`ko bt ntn`, `đc chưa mn`) thì dễ sửa sai hoặc biến đổi mất tự nhiên.
  3. **Rủi ro sửa quá tay (Over-correction / Hallucination):** Mô hình Seq2Seq tự do có xu hướng "viết lại" tên riêng, thuật ngữ tiếng Anh chen lẫn (`code`, `deploy`, `deadline`, `bug`), hoặc sửa luôn từ lóng mà người dùng cố ý giữ khi nhắn tin với bạn bè.

---

## 2. Bảng so sánh tổng hợp cho bài báo NCKH

| Mô hình | Kiến trúc | Số tham số | Tách từ ngoài? | Tốc độ (CPU/Edge) | Xử lý lỗi Telex/QWERTY | Xử lý Teencode / Chat xã giao | Vai trò khuyến nghị trong đề tài |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **PhoBERT-v2** | Encoder (MLM) | ~135M | Có (dễ vỡ) | Nhanh | Yếu (nếu dùng trực tiếp) | Rất yếu | **Baseline đối chứng cổ điển** |
| **BamiBERT** (2026) | Encoder (MLM, 2048 ctx) | ~102M | **Không** (Raw BPE) | **Rất nhanh** (1 forward pass) | Tốt nếu kết hợp Candidate / Edit-Tagging | Tốt **sau khi fine-tune** trên ViLexNorm + chat | **Xương sống tốt nhất cho Tầng 1 (Detector / Seq2Edit / Reranker)** |
| **nrl-ai Nôm (small)** | Seq2Seq (BARTpho-syl) | ~115M | Không | Trung bình (~50–120ms) | Khá | Yếu–Trung bình (chưa tối ưu slang/chat) | **Baseline SOTA sẵn có** |
| **nrl-ai Nôm (base)** | Seq2Seq (ViT5-base) | ~220M | Không | Chậm (~150–380ms) | Khá–Tốt | Trung bình | **Baseline chất lượng cao (nhưng nặng)** |
| **BARTpho-syllable** (fine-tuned) | Seq2Seq âm tiết | ~132M | Không | Trung bình | Tốt nếu có synthetic Telex | **Mạnh nhất trên ViLexNorm** (ERR 57.74%, P 93.32%) | **Tầng 2 (Fallback cho câu nhiều teencode phức tạp)** |
| **Qwen2.5-0.5B / Gemma-3-270M** | Decoder-only SLM | 270M–500M | Không | Chậm nếu không có PLD | Tốt sau LoRA + Distillation | Rất tốt (hiểu song ngữ Việt–Anh tốt!) | **Ứng viên SLM thế hệ mới (cần Quantization + Prompt Lookup Decoding)** |

---

## 3. Tại sao các mô hình hiện tại "rất dở" với tin nhắn xã giao tiếng Việt? (5 nguyên nhân gốc rễ để đưa vào phần Problem Statement của bài báo)

1. **Lệch phân bố miền dữ liệu (Formal vs. Conversational Domain Shift):** Phần lớn corpus tiền huấn luyện là báo chí, luật, Wikipedia — hầu như thiếu ngữ cảnh hội thoại tự nhiên (xưng hô `t/m`, trợ từ cuối câu `nha/nhé/ạ/đấy/á/ha`, từ cảm thán `trời ơi/ủa/ê`).
2. **Bản chất đặc thù của bộ gõ Telex tiếng Việt (Keystroke-Space vs. Character-Space):**
   * Trong tiếng Anh, khoảng cách Levenshtein ở mức ký tự phản ánh khá sát lỗi gõ phím.
   * Trong tiếng Việt Telex, chữ **`bò`** không phải là 2 phím mà là chuỗi phím **`b-o-f`**. Nếu ngón tay trượt từ phím `f` sang phím cạnh bên `d`, màn hình hiện **`bod`**!
   * Giữa `bod` và `bò`, khoảng cách ký tự bề mặt có vẻ xa (1 thay thế `d→null` + 1 biến đổi dấu `o→ò`), nhưng trong **không gian phím bấm Telex (`bof` ↔ `bod`)**, khoảng cách chỉ đúng **1 lỗi trượt phím vật lý (`f↔d`, khoảng cách QWERTY = 1.0)**!
   * Tương tự: `được` (`dduowcj`) → trượt `j↔k` thành `dduowck` hoặc `duowck`; `tiếng` (`tieengs`) → trượt `s↔d` thành `tieengd`; `học` (`hocj`) → đảo phím thành `hcoj`!
   * Các mô hình LLM/BERT chuẩn **không có thiên kiến quy nạp (inductive bias) về không gian phím Telex**, nên thường đoán sai `bod` thành `bỏ`, `bố`, `bộ` hoặc giữ nguyên `bod` (tưởng là từ tiếng Anh/tên riêng)!
3. **Tính đa nghĩa nặng của Teencode & viết tắt theo ngữ cảnh (Context-Dependent Ambiguity):**
   * `bt`: *"t ko **bt**"* (biết) vs *"hôm nay thấy **bt** thôi"* (bình thường) vs *"làm xong **bt** chưa"* (bài tập).
   * `hok`: *"m có đi **hok**?"* (không) vs *"t đang đi **hok**"* (học).
   * `t` / `m`: phụ thuộc mức độ thân mật và vai vế (`tôi/tao`, `mình/mày`).
4. **Mập mờ giữa "lỗi vô ý" và "phong cách cố ý" (Unintentional Typo vs. Intentional Slang):**
   * Người dùng nhắn *"hôm nay t đi ăn phở bod với mn nha"* có 2 nhu cầu hoàn toàn khác nhau:
     * **Chế độ Chuẩn hóa hoàn toàn (`formal`):** *"Hôm nay tôi đi ăn phở bò với mọi người nha"* (để gửi email, báo cáo, hoặc đưa vào NLP pipeline).
     * **Chế độ Sửa lỗi gõ khi chat (`casual`):** *"hôm nay t đi ăn phở **bò** với mn nha"* — **chỉ sửa `bod` → `bò`, giữ nguyên `t`, `mn`, `nha`**!
   * Hầu hết mô hình hiện nay **không tách biệt 2 chế độ này**, dẫn đến hoặc sửa hỏng phong cách chat (gây khó chịu cho người dùng), hoặc bỏ lọt lỗi gõ thật!
5. **Bài toán trộn ngôn ngữ (Vietnamese–English Code-Switching):**
   * Giới trẻ và dân văn phòng Việt Nam gõ rất nhiều câu kiểu: *"tối nay t **push code** xong rồi **review PR** nha, **deadline** gấp quá"*. Mô hình sửa lỗi không có cơ chế bảo vệ (Guard / High Precision Detector) sẽ sửa `push` → `phút`, `code` → `có để`, `PR` → `phải`!

---

## 4. Kết luận chọn mô hình cho đề tài

> **Không có 1 mô hình đơn lẻ sẵn có nào "ngon nhất cho mọi thứ" — giá trị khoa học của đề tài NCKH nằm ở việc kết hợp đúng điểm mạnh của từng mô hình!**

* **Chọn `Qualcomm-AI-Research/BamiBERT` (~102M)** làm **xương sống Encoder chính (Tầng 1)** thay vì PhoBERT (vì không cần tách từ ngoài, ngữ cảnh 2048, vocab BPE 20K rất hợp văn bản nhiễu và cực nhanh).
* **Lấy `nrl-ai/vn-spell-correction-small` / `base` và `PhoBERT`** làm **các mô hình đối chứng (Baselines)** trong bảng thực nghiệm.
* **Lấy `vinai/bartpho-syllable` (hoặc SLM lượng tử hóa như `Qwen2.5-0.5B-Instruct` LoRA)** làm **Tầng 2 dự phòng (Slow Path)** cho những đoạn câu có teencode dài/mất dấu hàng loạt mà Tầng 1 chưa đủ tự tin xử lý.

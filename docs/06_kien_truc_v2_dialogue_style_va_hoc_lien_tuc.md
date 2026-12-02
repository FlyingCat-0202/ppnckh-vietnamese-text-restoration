# 06. Kiến Trúc v2: Cá Nhân Hóa Văn Phong Người Dùng, Ngữ Cảnh Hội Thoại & Học Liên Tục Từ Chỉnh Sửa (Interactive Post-Edit Continual Learning)

> **Động lực nghiên cứu từ thực nghiệm bản v1 (`Sailor2-1B-Preserve`):**
> Khi thử nghiệm trực tiếp trên mô hình v1 chỉ nhìn từng câu đơn lẻ, 3 hạn chế cốt lõi xuất hiện:
> 1. **Mất ngữ cảnh hội thoại (Cross-turn Entity/Topic Loss):** Câu `"hoi tu xem sao"` bị sửa thành `"hỏi tự xem sao"`, dù câu ngay trước đó đối phương vừa nhắn `"thằng Tú đi đâu rồi nhỉ"`.
> 2. **Thiếu thích ứng văn phong theo đối tượng (Register & Idiolect Blindness):** Câu `"em nop bao cao ko kip thay oi"` giữ nguyên `"ko"` như khi chat với bạn thân, trong khi văn phong của người dùng với **Giảng viên/Sếp** luôn viết đầy đủ `"không"`, thêm `"ạ"`.
> 3. **Không học từ phản hồi chỉnh sửa của người dùng (Static Model):** Câu khẩu ngữ vùng miền `"mai di da banh ko m"` bị đoán nhầm thành `"mai đi đã bảnh ko m"`; người dùng sửa lại thành `"đá banh"` nhưng mô hình tĩnh không ghi nhớ cho lần gõ tiếp theo.

---

## 1. Kiến Trúc Đề Xuất v2: **Dual-Loop Continual Personalization (CLS)**

Lấy cảm hứng từ lý thuyết **Complementary Learning Systems (CLS — Hệ thống học bổ trợ Nhanh & Chậm)** trong khoa học nhận thức và NLP hiện đại, **ViTelex-SLM v2** kết hợp **Vòng học tức thì (Fast Online Memory, `< 1 ms`)** và **Vòng củng cố sâu (Slow Continual LoRA)**:

```mermaid
flowchart TD
    CTX["Cửa sổ hội thoại 3-5 lượt gần nhất (H)<br/>+ Đối tượng đang chat (contact_id)"] --> BASE
    IN["Câu người dùng đang gõ (x)"] --> BASE["SLM Hạt Nhân (Sailor2-1B GGUF / ViSoBERT ONNX)"]
    BASE --> Y0["Dự đoán cơ sở (y_base)"]
    CTX --> DIAL["Kênh Ngữ Cảnh Hội Thoại<br/>Kích hoạt tên riêng & chủ đề vừa nhắc (Tú, cháo, đồ án...)"]
    MEM[("UserStyleMemory (JSON cục bộ)<br/>1. Từ điển cụm từ & tên riêng cá nhân<br/>2. Văn phong theo contact (ko vs không, ạ/nha)<br/>3. Trọng số Online Perceptron theo ngữ cảnh")] --> REFINE
    Y0 --> REFINE["Bộ Tinh Chỉnh Cá Nhân Hóa & Hội Thoại"]
    DIAL --> REFINE
    REFINE --> YHAT["Gợi ý hiển thị cho người dùng (y_hat)"]
    YHAT --> UI{"Người dùng duyệt /<br/>chỉnh sửa lại thành y_user"}
    UI -- "Vòng Học Nhanh (< 1 ms)<br/>Có hiệu lực NGAY câu tiếp theo!" --> DIFF["Bộ Phân Tích Diff (x, y_hat, y_user)<br/>+ Cập nhật Online Passive-Aggressive<br/>+ Học quy tắc cụm từ & văn phong"]
    DIFF --> MEM
    UI -- "Vòng Học Chậm (Định kỳ)<br/>Củng cố vào trọng số mạng nơ-ron" --> BUF[("Continual LoRA Replay Buffer (.jsonl)<br/>Fine-tune lại Personal LoRA không quên kiến thức cũ")]
```

---

## 2. Công thức hóa toán học (Dùng trực tiếp cho mục Methodology trong bài báo NCKH)

### 2.1. Chấm điểm kết hợp 3 nguồn tri thức (SLM + Hội thoại + Văn phong cá nhân)
Với từ/cụm từ gốc $x_i$ tại vị trí $i$, khi chat với đối tượng $c$ và lịch sử hội thoại $H = (u_{t-k}, \dots, u_{t-1})$, ứng viên đầu ra $y_i \in \mathcal{C}(x_i)$ được chọn theo:

$$\hat{y}_i = \arg\max_{y \in \mathcal{C}(x_i)} \Big[ s_{\text{SLM}}(y \mid x) + \gamma \cdot s_{\text{dial}}(y \mid x_i, H) + \lambda \cdot s_{\text{user}}(y \mid x_{i-1:i+1}, c; \mathbf{w}_{\text{user}}) \Big]$$

Trong đó:
* $s_{\text{SLM}}(y \mid x)$: Điểm dự đoán nền từ mô hình ngôn ngữ nhỏ (`Sailor2-1B` hoặc `ViSoBERT`).
* $s_{\text{dial}}(y \mid x_i, H)$: Điểm kích hoạt ngữ cảnh hội thoại — tăng mạnh khi dạng bỏ dấu $\text{ strip }(y) = \text{ strip }(x_i)$ xuất hiện trong các thực thể/danh từ có dấu của $k$ tin nhắn gần nhất trong $H$ (ví dụ `tu` khớp với `Tú` ở lượt chat trước).
* $s_{\text{user}}(y \mid x_{i-1:i+1}, c; \mathbf{w}_{\text{user}})$: Điểm văn phong cá nhân hóa, tính bằng tổng trọng số đặc trưng tuyến tính học trực tuyến:
  $$s_{\text{user}} = w_{\text{phrase}}(x_{i:i+2} \to y_{i:i+2}) + w_{\text{contact}}(c, x_i \to y) + w_{\text{ctx}}(y_{i-1}, x_i \to y, x_{i+1}) + w_{\text{lex}}(x_i \to y)$$

### 2.2. Học trực tuyến tức thì từ thao tác sửa của người dùng (Online Passive-Aggressive Update)
Khi AI gợi ý $\hat{y}$ nhưng người dùng chỉnh sửa thành $y^*$ trước khi bấm gửi, hệ thống căn chỉnh bộ ba $(x, \hat{y}, y^*)$ và cập nhật tức thì tại mọi vị trí sai khác ($\hat{y}_i \neq y^*_i$):

$$\mathbf{w}_{\text{user}}^{(t+1)} = \mathbf{w}_{\text{user}}^{(t)} + \eta \cdot \Big( \Phi(x, y^*, c) - \Phi(x, \hat{y}, c) \Big)$$

* **Ưu điểm quyết định:**
  1. **Tốc độ `< 1 ms` trên CPU:** Ngay giây tiếp theo người dùng gõ lại cụm tương tự (ví dụ `"da banh"` → `"đá banh"` hoặc nhắn `"ko"` cho giảng viên → `"không"`), mô hình **sửa đúng ngay lập tức** mà không phải chờ fine-tune lại GPU!
  2. **Chống suy biến (Anti-Noise Guard):** Chỉ học từ các câu người dùng chủ động xác nhận/chỉnh sửa; hỗ trợ xóa hoặc giảm trọng số nếu người dùng đổi ý.
  3. **Tích lũy cho Continual LoRA:** Mọi cặp $(H, c, x, y^*)$ đều được lưu vào `continual_lora_buffer.jsonl`. Khi tích đủ 200–1.000 mẫu chỉnh sửa, Notebook 03 trộn **20% dữ liệu cá nhân + 80% dữ liệu hội thoại nền (Experience Replay)** để cập nhật LoRA mà không bị quên kiến thức chung (*Catastrophic Forgetting*).

---

## 3. Thiết kế thí nghiệm chứng minh tính vượt trội của v2 cho bài báo

Chạy trực tiếp bằng script `scripts/evaluate_v2_personalization.py` trên chính file `checkpoints/sailor2_1b_preserve_q4_k_m.gguf`:

| Hệ thống so sánh | Có ngữ cảnh hội thoại ($H$)? | Có nhớ văn phong (`contact`)? | Có học tức thì sau khi user sửa? | Kịch bản kiểm chứng |
| :--- | :---: | :---: | :---: | :--- |
| **v1 Single-Sentence SLM** | Không | Không | Không | Baseline hiện tại |
| **v2 + Dialogue Context** | **Có (3–5 lượt)** | Không | Không | Khử nhập nhằng tên riêng (`Tú` vs `tự`), chủ đề (`đồ` vs `đỗ`, `cháo` vs `chảo`) |
| **v2 Full (Dialogue + Style + Online Post-Edit)** | **Có (3–5 lượt)** | **Có** | **Có (`< 1 ms`)** | Đo đường cong học trực tuyến (*Online Adaptation Curve*): sai ở lượt 1 → user sửa → đúng 100% ở các lượt kế tiếp! |

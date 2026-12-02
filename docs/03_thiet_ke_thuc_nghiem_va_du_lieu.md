# 03. Thiết Kế Thực Nghiệm, Bộ Dữ Liệu & Lộ Trình Làm NCKH (Tối Ưu Cho RTX 4050 6GB)

---

## 1. Bộ dữ liệu (Datasets) chuẩn cần sử dụng

Để bài nghiên cứu có độ tin cậy khoa học cao và so sánh công bằng với các công trình trước, cần chia làm **3 nhóm dữ liệu**:

### 1.1. Benchmark công khai chuẩn quốc tế (để so sánh SOTA)
1. **ViLexNorm (EACL 2024 — UIT ĐHQG TP.HCM):**
   * Quy mô: **10.467 cặp câu** từ bình luận mạng xã hội tiếng Việt (chia sẵn train/dev/test 8:1:1).
   * Nguồn: Hugging Face (`SEACrowd/vilexnorm` hoặc GitHub chính thức của UIT).
   * Đặc điểm: Bao phủ rất tốt teencode, từ địa phương, viết tắt xã giao, lỗi chính tả thực tế.
2. **VSEC (Do et al., 2021 — Vietnamese Spell Correction):**
   * Quy mô: **9.341 câu**, 11.202 lỗi chính tả thực do người Việt tạo ra (nhầm dấu, nhầm phụ âm `s/x`, `tr/ch`, `d/gi`, lỗi gõ).
   * Dùng để kiểm chứng khả năng sửa lỗi chính tả cổ điển & kiểm tra xem mô hình có bị suy giảm trên văn bản chuẩn không.

### 1.2. Dữ liệu tăng cường nhiễu Telex & Chat xã giao (Synthetic Telex-Chat Corpus)
* **Vấn đề:** Ngay cả `ViLexNorm` và `VSEC` cũng **chưa có đủ** các lỗi trượt phím Telex sâu (như `bod` → `bò`, `dduowck` → `được`, `hcoj` → `học`, `tieengd` → `tiếng`) lẫn lỗi mất dấu một phần khi gõ nhanh trên điện thoại/máy tính.
* **Giải pháp (đã cài sẵn trong `src/synthetic_dataset.py`):**
  * Lấy văn bản hội thoại/bình luận sạch tiếng Việt (ví dụ từ các tập mở như UIT-VSFC, bình luận mạng xã hội đã làm sạch, phụ đề phim/hội thoại).
  * Áp dụng **Bộ sinh nhiễu Telex + QWERTY 2D + Teencode đa nghĩa** với xác suất có kiểm soát (15%–35% token/câu) và lưu kèm **nhãn phân loại lỗi (`error_type`)** cho từng token!
  * Nhờ có `error_type`, bạn vừa huấn luyện được mô hình, vừa làm được **phân tích lỗi theo từng nhóm (Error Breakdown Analysis)** cực kỳ thuyết phục trong bài báo!

### 1.3. Tập kiểm thử "Thực chiến tin nhắn hàng ngày" (In-house Hard Eval Set)
* Tự thu thập & gắn nhãn thủ công **300–500 câu** (đã tạo sẵn mẫu khởi đầu 30 câu trong `data/sample_eval_casual_vn.jsonl`) gồm 5 nhóm khó:
  1. Lỗi trượt phím Telex (`bod`, `dduowck`, `tieengd`, `nguwfoi`, `hcoj`).
  2. Teencode đa nghĩa cần ngữ cảnh (`bt`, `hok`, `t`, `m`, `đ`, `k`).
  3. Mất dấu nặng / mất dấu nửa câu (`hom nay t ko dc zui lam`).
  4. Câu trộn tiếng Anh – Việt (Code-Switching: `push code`, `fix bug`, `deadline`, `review`) — **bắt buộc KHÔNG sửa sai từ tiếng Anh**.
  5. **Hard Negatives (Câu đã đúng sẵn, có tên riêng/slang hợp lệ)** — dùng riêng để đo **Tỷ lệ sửa quá tay (Over-Correction Rate)**!

---

## 2. Hệ thống thước đo đánh giá (Evaluation Metrics)

Trong bài toán GEC / Text Normalization thời gian thực (giống Grammarly), **KHÔNG chỉ báo cáo Accuracy**, mà phải báo cáo đủ bộ 6 chỉ số chuẩn quốc tế (đã cài sẵn trong `src/evaluate.py`):

1. **Precision ($P$), Recall ($R$), và $F_{0.5}$:**
   $$F_{0.5} = \frac{(1 + 0.5^2) \cdot P \cdot R}{0.5^2 \cdot P + R} = \frac{1.25 \cdot P \cdot R}{0.25 \cdot P + R}$$
   * **Tại sao dùng $F_{0.5}$ thay vì $F_1$?** Trong ứng dụng gõ văn bản thực tế, **sửa sai một từ vốn đang đúng (False Positive)** gây ức chế gấp đôi việc bỏ sót một lỗi (False Negative). $F_{0.5}$ đánh trọng số cho Precision gấp đôi Recall — đây là thước đo tiêu chuẩn của cộng đồng GEC/Grammarly!
2. **ERR (Error Reduction Rate — chuẩn của bài báo ViLexNorm):**
   $$\text{ERR} = \frac{\text{Acc}_{\text{model}} - \text{Acc}_{\text{LAI}}}{1 - \text{Acc}_{\text{LAI}}}$$
   *(LAI = Leave-As-Is, tức độ chính xác nếu không sửa gì cả).*
3. **Word Accuracy & Exact Sentence Match:** Tỷ lệ đúng mức âm tiết và tỷ lệ sửa đúng trọn vẹn cả câu.
4. **Over-Correction Rate (FPR trên các token vốn đúng):** Tỷ lệ % từ đúng bị mô hình sửa bậy — chỉ số tối quan trọng với văn bản chat có từ lóng và tiếng Anh!
5. **Latency (P50 / P95 ms/câu) & Throughput (câu/giây):** Đo trên cùng 1 cấu hình CPU & GPU (cần đạt P95 < 50 ms cho trải nghiệm thời gian thực).
6. **Model Footprint (MB RAM/VRAM & Số tham số):** Chứng minh tính "nhỏ gọn" của SLM so với LLM.

---

## 3. Khung bảng thực nghiệm mẫu cho bài báo (Main Results & Ablation Study)

### Bảng 1: So sánh với các mô hình cơ sở (Baselines)
| Mô hình | Params | VRAM / RAM | ViLexNorm ($F_{0.5}$ / ERR) | VSEC ($F_{0.5}$) | Casual-Telex Set ($F_{0.5}$) | Over-Correction (%) ↓ | Latency P95 CPU (ms) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Leave-As-Is (Không sửa) | 0 | 0 | — / 0.0% | — | — | 0.0% | 0.0 |
| PhoBERT-v2 MLM Baseline | 135M | ~550 MB | *đo* | *đo* | *đo* | *đo* | *đo* |
| nrl-ai Nôm-small (BARTpho) | 115M | ~530 MB | *đo* | *đo* | *đo* | *đo* | *đo* |
| nrl-ai Nôm-base (ViT5) | 220M | ~900 MB | *đo* | *đo* | *đo* | *đo* | *đo* |
| **ViTelex-SLM (Đề xuất - Tầng 1 ONNX)** | **102M** | **~130 MB (INT8)** | *mục tiêu* | *mục tiêu* | **Vượt trội** | **Rất thấp (<1.5%)** | **< 25 ms** |
| **ViTelex-SLM (Đề xuất - Full Cascade)** | **102M+LoRA** | **~300 MB (INT8)** | **SOTA / Cạnh tranh** | **Cao** | **Cao nhất** | **Thấp (<2%)** | **< 45 ms** |

### Bảng 2: Nghiên cứu loại trừ (Ablation Study — Chứng minh đóng góp của từng ý tưởng)
1. Full **ViTelex-SLM**
2. `w/o Reverse-Telex Channel` (bỏ suy ngược phím Telex → kiểm chứng độ sụt giảm mạnh trên nhóm lỗi như `bod`, `dduowck`, `tieengd`)
3. `w/o QWERTY 2D Distance Weighting` (dùng Levenshtein phẳng thay cho khoảng cách bàn phím vật lý)
4. `w/o Confidence Gate / Detector` (ép sửa mọi từ → chứng minh Over-Correction tăng vọt)
5. `w/o Slow Path (Tầng 2)` (chỉ giữ Tầng 1 → đánh đổi Latency cực thấp vs giảm nhẹ Recall trên teencode dài)
6. `FP32 vs ONNX INT8 Quantization` (chứng minh tốc độ tăng 2.5×–4× trong khi $F_{0.5}$ giảm < 0.5%).

---

## 4. Lộ trình thực nghiệm 10–12 tuần trên máy cá nhân (RTX 4050 6GB VRAM)

Máy của bạn có **RTX 4050 Laptop (6GB VRAM)** và **Python 3.11** — hoàn toàn đủ mạnh để train và benchmark SLM nếu cấu hình đúng:
* **Mẹo tối ưu VRAM 6GB:**
  * Dùng **BF16 / FP16** (`torch.bfloat16` được RTX 40-series Ada Lovelace hỗ trợ phần cứng rất nhanh!).
  * Bật **Gradient Checkpointing** + **Gradient Accumulation** (`per_device_train_batch_size=8`, `grad_accum=4` → effective batch = 32).
  * Dùng **LoRA (`r=16, alpha=32`)** nếu fine-tune `BARTpho-syllable` hoặc `Qwen2.5-0.5B-Instruct` (chỉ tốn ~2.5–3.8 GB VRAM!).
  * Xuất mô hình sang **ONNX Runtime + INT8 Dynamic Quantization** (máy bạn đã có sẵn `onnxruntime`) để chạy suy luận thực tế cực nhanh trên CPU!

### Kế hoạch từng giai đoạn
* **Tuần 1–2 (Hiện tại — đã dựng sẵn bộ khung trong `D:\PPNCKH`):**
  * Chạy thử bộ sinh ứng viên Reverse-Telex + QWERTY + Teencode (`src/`), kiểm tra trên `data/sample_eval_casual_vn.jsonl`.
  * Cài môi trường Python 3.11 + PyTorch CUDA + Transformers + Hugging Face Datasets.
* **Tuần 3–4 (Dữ liệu & Baselines):**
  * Tải `ViLexNorm` và `VSEC`, sinh thêm tập dữ liệu huấn luyện Telex/QWERTY/Chat bằng `src/synthetic_dataset.py` (~50.000–100.000 cặp câu).
  * Chạy `scripts/benchmark_models.py` để lấy đầy đủ số liệu Baseline của PhoBERT, BamiBERT gốc và `nrl-ai/vn-spell-correction-small/base`.
* **Tuần 5–7 (Huấn luyện mô hình đề xuất):**
  * Huấn luyện **Tầng 1:** Fine-tune `Qualcomm-AI-Research/BamiBERT` làm **Detector + Contextual Reranker / Edit-Tagger** trên ViLexNorm + VSEC + Synthetic Telex-Chat.
  * Huấn luyện **Tầng 2:** Fine-tune LoRA cho `vinai/bartpho-syllable` (hoặc `Qwen2.5-0.5B-Instruct` với control token `<casual>`/`<formal>`) bằng `scripts/train_seq2seq_lora.py`.
* **Tuần 8–9 (Tối ưu tốc độ & Ablation Study):**
  * Export ONNX INT8, áp dụng Constrained Decoding & Cascade Threshold Tuning ($\tau$).
  * Chạy đủ bảng Main Results + Ablation Study + Error Analysis (phân tích các ca thành công và thất bại).
* **Tuần 10–12 (Viết bài báo & Demo ứng dụng):**
  * Đóng gói demo FastAPI / Web / Browser Extension kiểu Grammarly chạy thực tế dưới 50ms để trình diễn trước hội đồng NCKH.
  * Hoàn thiện bản thảo bài báo (Cấu trúc chuẩn: Abstract, Introduction, Related Work, Proposed Methodology, Experiments & Ablation, Case Study, Conclusion).

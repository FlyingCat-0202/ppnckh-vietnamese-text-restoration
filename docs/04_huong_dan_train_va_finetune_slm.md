# 04. Hướng Dẫn Train / Fine-Tune AI Hiểu Ngữ Cảnh & Giữ Nguyên Teencode (RTX 4050 6GB)

> **Bài toán cốt lõi:**
> - **Giữ nguyên 100% teencode & viết tắt cố ý:** `t` → `t`, `m` → `m`, `ko` → `ko`, `dc` → `dc`, `mn` → `mn`, `ntn` → `ntn`, `push code` → `push code`.
> - **AI thực sự hiểu ngữ cảnh sâu để khôi phục dấu & sửa lỗi Telex:**
>   - `t muon do xe` → **`t muốn đỗ xe`** *(biết `đỗ xe` chứ không phải `đó xe` / `đồ xe`)*
>   - `m co bi ngu ko` → **`m có bị ngu ko`** *(biết `bị ngu` chứ không phải `bị ngủ`, khác hoàn toàn `t di ngu day` → `t đi ngủ đây`!)*
>   - `hnay t an phor bod vs mn` → **`hnay t ăn phở bò vs mn`** *(sửa lỗi trượt phím Telex `bod → bò`, giữ nguyên `hnay`, `t`, `vs`, `mn`)*

---

## 1. Tại sao nên train `BamiBERT-ViRestore` làm mô hình chính (so với Seq2Seq / LLM)?

Khi đã chốt quy tắc **giữ nguyên teencode**, một tính chất cực đẹp xảy ra: **gần như mọi lỗi khôi phục dấu và sửa phím Telex đều ánh xạ 1-từ-sang-1-từ** (`t→t`, `muon→muốn`, `do→đỗ`, `xe→xe`, `bod→bò`, `dduowck→được`)!

Nhờ đó, ta xây dựng được kiến trúc **BamiBERT-ViRestore** (`src/bamibert_model.py`, ~107M tham số):

```text
Input:  "m   co   bi   ngu  ko"
         ↓    ↓    ↓    ↓    ↓
   [ Qualcomm-AI-Research/BamiBERT (12 layers, 1 forward pass!) ]
         ↓    ↓    ↓    ↓    ↓
   Word-level Contextual Vectors h_0 .. h_4  (nhìn toàn bộ ngữ cảnh trái & phải!)
         ├──► Action Gate Head    : [KEEP, FIX, FIX, KEEP, KEEP]
         └──► Syllable Head (~7K) : Constrained Masking chỉ chấm điểm trong tập ứng viên C(w_i)!
              - "m", "ko" -> teencode_preserve -> giữ nguyên 100%
              - "ngu"     -> chỉ xét {ngu, ngủ, ngũ, ngụ...} -> ngữ cảnh "m có bị _ ko" chọn "ngu"!
              - "do"      -> chỉ xét {do, đỗ, đó, đồ, đổ...} -> ngữ cảnh "t muốn _ xe" chọn "đỗ"!
              - "bod"     -> ứng viên Telex {bò, bỏ, bố...}  -> ngữ cảnh "ăn phở _" chọn "bò"!
```

**3 lợi ích vượt trội cho bài NCKH:**
1. **Hiểu ngữ cảnh thật 2 chiều** (toàn bộ 12 tầng Transformer của BamiBERT được fine-tune trên hàng chục nghìn câu bình luận/chat tiếng Việt thật).
2. **Không bao giờ bịa từ (Zero Hallucination)** và **không bao giờ sửa bậy teencode** nhờ **Constrained Candidate Masking**.
3. **Nhanh gấp 10×–20× Seq2Seq** (1 lần forward pass ~10–15 ms trên RTX 4050 GPU), đồng thời chạy mượt trong **~2.5–3.2 GB VRAM** (BF16).

Ngoài ra, dự án vẫn cung cấp sẵn script fine-tune **LoRA cho `BARTpho-syllable` (132M)** và **`Qwen2.5-0.5B-Instruct` (500M)** trên **cùng 1 tập dữ liệu** để bạn lập bảng so sánh định lượng trong bài báo NCKH!

---

## 2. Cài đặt môi trường GPU (chỉ làm 1 lần, dùng Python 3.11)

Máy của bạn có **RTX 4050 Laptop (6GB VRAM)** và đã cài sẵn **Python 3.11**. Mở PowerShell tại `D:\PPNCKH` và chạy:

```powershell
cd D:\PPNCKH
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài PyTorch hỗ trợ CUDA 12.4 cho RTX 4050
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Cài Transformers, Datasets, PEFT, ONNX...
pip install -r requirements.txt

# Kiểm tra GPU đã nhận chưa (phải in ra True và RTX 4050)
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Bước 1 — Tải dữ liệu hội thoại tiếng Việt thật & tạo cặp train giữ nguyên teencode

Script `scripts/prepare_training_data.py` sẽ tự động tải các bộ bình luận / hội thoại tiếng Việt thật trên Hugging Face (`UIT-VSFC`, `ViCTSD`, `ViHSD`, `ViLexNorm` — tổng ~40.000–60.000 câu sạch có dấu), sau đó:
1. Chèn teencode vào **CẢ đầu vào lẫn đầu ra** (`tôi muốn đỗ xe` → target `t muốn đỗ xe`; `mày có bị ngu không` → target `m có bị ngu ko`) để AI học vừa giữ teencode vừa hiểu ngữ cảnh xung quanh teencode.
2. Tạo 4 dạng nhiễu trên các từ tiếng Việt còn lại: mất dấu toàn câu (45%), lỗi trượt phím Telex + mất dấu một phần (35%), lỗi vùng miền `hỏi/ngã`, `s/x`, `ch/tr` (10%), và câu sạch Hard-Negative (10%).

```powershell
# Tải dữ liệu thật từ Hugging Face và sinh ~100,000+ cặp train/val (~2-3 phút)
python scripts\prepare_training_data.py --out-dir data\processed --views-per-sentence 3

# (Tùy chọn) Nếu bạn có thêm file .txt chứa comment Facebook / phụ đề phim / chat thật:
python scripts\prepare_training_data.py --out-dir data\processed --custom-txt my_vietnamese_chat.txt
```

---

## 4. Bước 2 — Train / Fine-Tune AI trên RTX 4050 6GB

### Lựa chọn A (Khuyên dùng số 1 — Nhanh nhất, chuẩn NCKH nhất): Train `BamiBERT-ViRestore`

```powershell
python scripts\train_bamibert_context.py `
    --train-jsonl data\processed\train_preserve.jsonl `
    --val-jsonl data\processed\val_preserve.jsonl `
    --backbone Qualcomm-AI-Research/BamiBERT `
    --output-dir checkpoints\bamibert-virestore `
    --epochs 5 `
    --batch-size 16 `
    --grad-accum 2
```

*Sau mỗi epoch, script tự động in kết quả thử nghiệm trực tiếp trên chính các câu khó (`t muon do xe`, `m co bi ngu ko`, `t di ngu day mai hoc som`, `hnay t di an phor bod vs mn`, `cau nay sua dduowck ko m`) để bạn quan sát AI tiến bộ từng epoch!*

> **Mẹo phòng khi thiếu VRAM:** Nếu VRAM gần chạm 6GB, giảm `--batch-size 8 --grad-accum 4` (tổng batch hiệu dụng vẫn là 32, kết quả hội tụ y hệt).
> **Nếu muốn so sánh backbone khác cho bài báo:** Chỉ cần đổi `--backbone uitnlp/visobert` hoặc `--backbone xlm-roberta-base`!

### Lựa chọn B (So sánh mô hình sinh Seq2Seq trong bài báo): Fine-tune LoRA `BARTpho-syllable` hoặc `nrl-ai/vn-spell-correction-small`

```powershell
python scripts\train_seq2seq_lora.py `
    --arch seq2seq `
    --model-id vinai/bartpho-syllable `
    --train-jsonl data\processed\train_preserve.jsonl `
    --eval-jsonl data\processed\val_preserve.jsonl `
    --output-dir checkpoints\bartpho-preserve-lora `
    --epochs 3 --batch-size 8 --grad-accum 4
```

### Lựa chọn C (So sánh Decoder-only SLM trong bài báo): Fine-tune LoRA `Qwen2.5-0.5B-Instruct`

```powershell
python scripts\train_seq2seq_lora.py `
    --arch causal `
    --model-id Qwen/Qwen2.5-0.5B-Instruct `
    --train-jsonl data\processed\train_preserve.jsonl `
    --eval-jsonl data\processed\val_preserve.jsonl `
    --output-dir checkpoints\qwen05b-preserve-lora `
    --epochs 2 --batch-size 4 --grad-accum 8
```

---

## 5. Bước 3 — Chạy thử tương tác bằng chính AI bạn vừa train!

```powershell
python scripts\demo_cli.py `
    --scorer trained-bamibert `
    --ckpt checkpoints\bamibert-virestore `
    --mode preserve `
    --interactive
```

Gõ thử bất kỳ câu nào như:
* `t muon do xe` → `t muốn đỗ xe`
* `m co bi ngu ko` → `m có bị ngu ko`
* `t di ngu day mai hoc som` → `t đi ngủ đây mai học sớm`
* `hnay t an phor bod vs mn` → `hnay t ăn phở bò vs mn`
* `toi nay t push code xong roi review PR nha` → `tối nay t push code xong rồi review PR nha`

# PPNCKH — Mô Hình Ngôn Ngữ Nhỏ (SLM) Chuẩn Hóa & Khôi Phục Văn Bản Tiếng Việt Theo Ngữ Cảnh

> **Đề tài NCKH:** Nghiên cứu, phát triển mô hình ngôn ngữ nhỏ phục vụ chuẩn hóa và khôi phục văn bản tiếng Việt theo ngữ cảnh (*Context-Aware Vietnamese Text Normalization & Restoration using Small Language Models*).
>
> **Mục tiêu thực tiễn:** Xây dựng hệ thống sửa lỗi khi người dùng đang gõ theo thời gian thực (Grammarly-style, độ trễ mục tiêu `< 30–50 ms/câu`), xử lý tốt văn bản xã giao hàng ngày (teencode, tiếng lóng, viết tắt, thiếu dấu, lỗi gõ phím QWERTY và lỗi bộ gõ Telex như `bod` → `bò`, `dduowck` → `được`) mà không phụ thuộc LLM đắt đỏ.

---

## 1. Cấu trúc thư mục (`D:\PPNCKH`)

```text
D:\PPNCKH\
├── README.md                                        # Tài liệu tổng quan & hướng dẫn chạy nhanh
├── requirements.txt                                 # Thư viện Python (Core & Neural/Training)
├── docs\
│   ├── 01_tong_quan_va_so_sanh_mo_hinh.md           # So sánh PhoBERT, BamiBERT, nrl-ai Nôm, BARTpho, ViT5, SLM
│   ├── 02_cac_phuong_phap_va_kien_truc_de_xuat.md   # Các phương pháp nổi tiếng + Kiến trúc Lai 2 tầng đề xuất
│   └── 03_thiet_ke_thuc_nghiem_va_du_lieu.md        # Bộ dữ liệu (ViLexNorm, VSEC), Metric, Ablation & Lộ trình GPU 6GB
├── data\
│   └── sample_eval_casual_vn.jsonl                  # Bộ dữ liệu mẫu (30 câu chat xã giao, Telex, teencode, hard-negative)
├── src\
│   ├── __init__.py
│   ├── vietnamese_phonology.py                      # Kiểm tra cấu trúc âm tiết tiếng Việt & từ điển âm tiết chuẩn
│   ├── telex_engine.py                              # Bộ mã hóa/giải mã Telex 2 chiều (bò <-> bof, được <-> dduowcj)
│   ├── qwerty_noise.py                              # Bản đồ khoảng cách phím QWERTY 2D & mô phỏng nhiễu gõ phím/Telex
│   ├── teencode_lexicon.py                          # Từ điển teencode/viết tắt đa nghĩa theo ngữ cảnh + chế độ Formal/Casual
│   ├── candidate_generator.py                       # Sinh ứng viên đa kênh (Telex + QWERTY + Dấu thanh + Teencode)
│   ├── contextual_scorer.py                         # Bộ chấm điểm ngữ cảnh (Noisy Channel + BamiBERT MLM + Seq2Seq Fallback)
│   ├── synthetic_dataset.py                         # Sinh dữ liệu huấn luyện nhiễu thực tế từ văn bản sạch
│   └── evaluate.py                                  # Đánh giá Precision, Recall, F0.5, ERR, Over-Correction & Latency P50/P95
├── scripts\
│   ├── demo_cli.py                                  # Chạy thử sửa câu & phân tích ứng viên theo thời gian thực
│   ├── benchmark_models.py                          # So sánh thực nghiệm hệ thống đề xuất vs BamiBERT / Nôm / BARTpho
│   └── train_seq2seq_lora.py                        # Script mẫu fine-tune LoRA cho RTX 4050 (6GB VRAM)
└── tests\
    └── test_pipeline.py                             # Kiểm thử tự động (Telex, QWERTY `bod`->`bò`, Teencode, Evaluation)
```

---

## 2. Khởi chạy nhanh (không cần tải model lớn trước)

Phần lõi **Reverse-Telex + QWERTY Candidate Generator + Statistical Contextual Reranker** chạy thuần Python, **0 thư viện nặng**, tốc độ `< 5 ms/câu`:

```powershell
cd D:\PPNCKH
python -m unittest discover -s tests -v
python scripts\demo_cli.py
python scripts\demo_cli.py --eval data\sample_eval_casual_vn.jsonl
```

### Chạy với Neural Reranker (BamiBERT) hoặc so sánh với nrl-ai Nôm (cần PyTorch + Transformers, khuyến nghị Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Chạy demo với BamiBERT (Qualcomm-AI-Research/BamiBERT) làm bộ chấm điểm ngữ cảnh
python scripts\demo_cli.py --scorer bamibert

# Chạy benchmark so sánh giữa Hybrid Baseline, BamiBERT Reranker và nrl-ai Nôm
python scripts\benchmark_models.py --data data\sample_eval_casual_vn.jsonl
```

---

## 3. Đọc tài liệu nghiên cứu theo thứ tự

1. [01_tong_quan_va_so_sanh_mo_hinh.md](docs/01_tong_quan_va_so_sanh_mo_hinh.md) — Giải đáp chi tiết: *PhoBERT vs BamiBERT vs nrl-ai Nôm cái nào tốt, vì sao chúng yếu ở văn bản chat xã giao?*
2. [02_cac_phuong_phap_va_kien_truc_de_xuat.md](docs/02_cac_phuong_phap_va_kien_truc_de_xuat.md) — Hệ thống hóa các phương pháp kinh điển & hiện đại (Telex Confusion-Set, Soft-Masked BERT, GECToR/Seq2Edit, Prompt Lookup Decoding, Knowledge Distillation) và kiến trúc đề xuất cho bài báo NCKH.
3. [03_thiet_ke_thuc_nghiem_va_du_lieu.md](docs/03_thiet_ke_thuc_nghiem_va_du_lieu.md) — Bộ dữ liệu chuẩn quốc tế (`ViLexNorm`, `VSEC`), phương pháp đánh giá (`F0.5`, `ERR`, `Over-Correction`, `Latency`), thiết kế Ablation Study và kế hoạch train trên GPU RTX 4050 6GB.

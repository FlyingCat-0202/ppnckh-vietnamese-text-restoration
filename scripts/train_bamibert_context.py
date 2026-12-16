"""Train BamiBERT-ViRestore: Fast Context-Aware, Teencode-Preserving Vietnamese SLM.

Optimized for NVIDIA RTX 4050 Laptop (6GB VRAM) using BF16 mixed precision + gradient checkpointing.
Learns deep bidirectional Vietnamese context while keeping teencode intact:
    - "t muon do xe"          -> "t muốn đỗ xe"
    - "m co bi ngu ko"        -> "m có bị ngu ko"
    - "t di ngu day mai hoc"  -> "t đi ngủ đây mai học"
    - "t an phor bod vs mn"   -> "t ăn phở bò vs mn"

Quickstart:
    # Step 1: Prepare real Vietnamese social/chat dataset (auto-downloads HF corpora)
    python scripts/prepare_training_data.py --out-dir data/processed --views-per-sentence 3

    # Step 2: Train BamiBERT-ViRestore on RTX 4050 6GB VRAM
    python scripts/train_bamibert_context.py \
        --train-jsonl data/processed/train_preserve.jsonl \
        --val-jsonl data/processed/val_preserve.jsonl \
        --backbone Qualcomm-AI-Research/BamiBERT \
        --output-dir checkpoints/bamibert-virestore \
        --epochs 5 --batch-size 16 --grad-accum 2

    # Step 3: Run interactive Grammarly-style demo with your newly trained AI!
    python scripts/demo_cli.py --scorer trained-bamibert --ckpt checkpoints/bamibert-virestore --interactive
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bamibert_model import (
    KEEP_ID,
    SyllableVocab,
    TrainedBamiBERTScorer,
    build_bamibert_model_class,
    encode_words_with_spans,
)
from src.candidate_generator import VietnameseCandidateGenerator
from src.contextual_scorer import ViTelexNormalizer
from src.evaluate import compute_metrics
from src.synthetic_dataset import make_teencode_preserving_pair
from src.teencode_lexicon import PRESERVED_TEENCODE_TOKENS, PROTECTED_CODE_SWITCH_WORDS
from src.vietnamese_phonology import is_valid_vietnamese_syllable, normalize_nfc

SANITY_CHECK_SENTENCES = [
    "t muon do xe",
    "m co bi ngu ko",
    "t di ngu day mai hoc som",
    "hnay t di an phor bod vs mn",
    "cau nay sua dduowck ko m",
    "toi nay t push code xong roi review PR nha",
]


def load_aligned_jsonl(path: Path) -> List[Tuple[List[str], List[str]]]:
    pairs: List[Tuple[List[str], List[str]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        inp_words = normalize_nfc(rec["input"].strip()).split()
        tgt_words = normalize_nfc(rec.get("target", rec.get("target_casual", "")).strip()).split()
        if inp_words and len(inp_words) == len(tgt_words):
            pairs.append((inp_words, tgt_words))
    return pairs


def build_vocab_with_corpus(train_pairs: Sequence[Tuple[List[str], List[str]]], min_freq: int = 2) -> SyllableVocab:
    vocab = SyllableVocab()
    counter: Counter = Counter()
    for _inp, tgt in train_pairs:
        for w in tgt:
            low = w.lower()
            if low in PRESERVED_TEENCODE_TOKENS or low in PROTECTED_CODE_SWITCH_WORDS:
                continue
            if is_valid_vietnamese_syllable(low):
                counter[low] += 1
    for syl, freq in counter.items():
        if freq >= min_freq:
            vocab.add(syl)
    return vocab


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Train BamiBERT-ViRestore Context-Aware Vietnamese SLM")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--backbone", type=str, default="Qualcomm-AI-Research/BamiBERT")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/bamibert-virestore"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--encoder-lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--max-subwords", type=int, default=160)
    parser.add_argument(
        "--pooling",
        choices=["mean", "first"],
        default="mean",
        help="Subword-to-word pooling strategy ('first' aligns 1-to-1 with Notebook 02 ONNX export).",
    )
    parser.add_argument(
        "--dynamic-noise",
        action="store_true",
        help="Regenerate fresh synthetic noise views on the fly each epoch from clean targets to reduce overfitting.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=2,
        help="Early stopping patience (epochs without Val F0.5 improvement; 0 disables early stopping).",
    )
    parser.add_argument("--save-every-steps", type=int, default=300, help="Atomic checkpoint save interval.")
    parser.add_argument("--resume", action="store_true", help="Auto-resume from last_training_state.pt in output-dir.")
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
    except ImportError as exc:
        raise SystemExit(
            "Thiếu PyTorch hoặc Transformers!\n"
            "Hãy tạo venv Python 3.11 và cài thư viện:\n"
            "  py -3.11 -m venv .venv\n"
            "  .\\.venv\\Scripts\\Activate.ps1\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu124\n"
            "  pip install -r requirements.txt"
        ) from exc

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[GPU] Đang dùng {gpu_name} (BF16 mixed precision enabled)")
    else:
        device = "cpu"
        print("[CPU] Không phát hiện CUDA GPU, sẽ train trên CPU (chậm hơn GPU nhiều).")

    train_pairs = load_aligned_jsonl(args.train_jsonl)
    val_pairs = load_aligned_jsonl(args.val_jsonl)
    if not train_pairs:
        raise SystemExit(f"Không có dữ liệu hợp lệ trong {args.train_jsonl}")

    vocab_file = args.output_dir / "syllable_vocab.json"
    if args.resume and vocab_file.exists():
        vocab = SyllableVocab.load(vocab_file)
        print(f"[Resume] Giữ nguyên SyllableVocab cũ từ {vocab_file} ({len(vocab):,} âm tiết)")
    else:
        vocab = build_vocab_with_corpus(train_pairs)
    print(f"[Data] Train: {len(train_pairs):,} câu | Val: {len(val_pairs):,} câu | Syllable Vocab: {len(vocab):,}")

    tokenizer = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    class RestoreDataset(Dataset):
        def __init__(
            self,
            pairs: Sequence[Tuple[List[str], List[str]]],
            dynamic_noise: bool = False,
            base_seed: int = 42,
        ) -> None:
            self.pairs = pairs
            self.dynamic_noise = dynamic_noise
            self.base_seed = base_seed
            self.epoch = 1

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

        def __len__(self) -> int:
            return len(self.pairs)

        def __getitem__(self, idx: int) -> Dict[str, object]:
            inp_words, tgt_words = self.pairs[idx]
            if self.dynamic_noise:
                # Resample noise per epoch on the fly so the model does not memorize fixed corruption patterns
                local_rng = random.Random(self.base_seed + self.epoch * 1_000_003 + idx)
                dyn_in, dyn_tgt, _ = make_teencode_preserving_pair(" ".join(tgt_words), local_rng)
                dyn_in_w = dyn_in.split()
                dyn_tgt_w = dyn_tgt.split()
                if len(dyn_in_w) == len(dyn_tgt_w) and dyn_in_w:
                    inp_words, tgt_words = dyn_in_w, dyn_tgt_w

            input_ids, spans = encode_words_with_spans(tokenizer, inp_words, max_subwords=args.max_subwords)
            n_words = len(spans)
            syl_labels: List[int] = []
            act_labels: List[int] = []

            for w_in, w_tgt in zip(inp_words[:n_words], tgt_words[:n_words]):
                in_low = w_in.lower()
                tgt_low = w_tgt.lower()
                changed = 1 if in_low != tgt_low else 0
                act_labels.append(changed)

                if tgt_low in PRESERVED_TEENCODE_TOKENS or tgt_low in PROTECTED_CODE_SWITCH_WORDS:
                    # Teencode & code-switching ALWAYS map to <KEEP>
                    syl_labels.append(KEEP_ID)
                else:
                    sid = vocab.get_id(tgt_low, default=-1)
                    if sid > 0:
                        # Map valid Vietnamese syllables (even unchanged ones like 'ngu' in 'm có bị ngu ko')
                        # to their exact syllable class so the model learns deep contextual P(ngu | context) vs P(ngủ | context)!
                        syl_labels.append(sid)
                    elif changed == 0:
                        syl_labels.append(KEEP_ID)
                    else:
                        syl_labels.append(-100)  # ignore rare OOV target

            return {
                "input_ids": input_ids,
                "spans": spans,
                "syl_labels": syl_labels,
                "act_labels": act_labels,
                "inp_words": list(inp_words[:n_words]),
                "tgt_words": list(tgt_words[:n_words]),
            }

    def collate_fn(batch: List[Dict[str, object]]) -> Dict[str, object]:
        max_len = max(len(item["input_ids"]) for item in batch)
        max_w = max(len(item["spans"]) for item in batch)

        ids_padded, attn_padded = [], []
        syl_padded, act_padded = [], []
        spans_batch = []
        inp_words_batch = []
        tgt_words_batch = []

        for item in batch:
            ids = item["input_ids"]
            pad_n = max_len - len(ids)
            ids_padded.append(ids + [pad_id] * pad_n)
            attn_padded.append([1] * len(ids) + [0] * pad_n)
            spans_batch.append(item["spans"])
            inp_words_batch.append(item["inp_words"])
            tgt_words_batch.append(item["tgt_words"])

            w_pad = max_w - len(item["syl_labels"])
            syl_padded.append(item["syl_labels"] + [-100] * w_pad)
            act_padded.append(item["act_labels"] + [-100] * w_pad)

        return {
            "input_ids": torch.tensor(ids_padded, dtype=torch.long),
            "attention_mask": torch.tensor(attn_padded, dtype=torch.long),
            "word_spans": spans_batch,
            "syllable_labels": torch.tensor(syl_padded, dtype=torch.long),
            "action_labels": torch.tensor(act_padded, dtype=torch.long),
            "inp_words": inp_words_batch,
            "tgt_words": tgt_words_batch,
        }

    train_dataset = RestoreDataset(train_pairs, dynamic_noise=args.dynamic_noise, base_seed=args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        RestoreDataset(val_pairs, dynamic_noise=False, base_seed=args.seed),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    model_cls = build_bamibert_model_class()
    model = model_cls(backbone_name=args.backbone, vocab_size=len(vocab), pooling=args.pooling)
    if not args.no_grad_checkpointing:
        model.enable_gradient_checkpointing()
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] BamiBERT-ViRestore khởi tạo xong: {total_params / 1e6:.2f}M tham số")

    # Differential learning rate: slower for pretrained BamiBERT, faster for classification heads
    encoder_params = list(model.encoder.parameters())
    head_params = (
        list(model.norm.parameters())
        + list(model.action_head.parameters())
        + list(model.syllable_head.parameters())
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": args.encoder_lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.08 * total_steps)),
        num_training_steps=total_steps,
    )

    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    best_val_f05 = -1.0
    epochs_without_improve = 0
    start_epoch = 1
    resume_step = 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.output_dir / "last_training_state.pt"

    def _atomic_save_state(ep: int, st: int, best: float) -> None:
        tmp = state_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "epoch": ep,
                "step_in_epoch": st,
                "best_val_f05": best,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
            },
            tmp,
        )
        tmp.replace(state_path)
        vocab.save(args.output_dir / "syllable_vocab.json")

    if args.resume and state_path.exists():
        st_obj = torch.load(state_path, map_location=device)
        model.load_state_dict(st_obj["model_state"])
        optimizer.load_state_dict(st_obj["optimizer_state"])
        scheduler.load_state_dict(st_obj["scheduler_state"])
        start_epoch = st_obj["epoch"]
        resume_step = st_obj.get("step_in_epoch", 0)
        best_val_f05 = st_obj.get("best_val_f05", st_obj.get("best_val_acc", -1.0))
        print(f"[Resume OK] Tiếp tục từ Epoch {start_epoch}, step {resume_step} | Best Val F0.5: {best_val_f05*100:.2f}%")

    # Prepare candidate generator once for end-of-epoch live sanity check
    cand_gen = VietnameseCandidateGenerator()

    for epoch in range(start_epoch, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        trained_steps = 0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, start=1):
            if epoch == start_epoch and step <= resume_step:
                continue
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            syl_labels = batch["syllable_labels"].to(device, non_blocking=True)
            act_labels = batch["action_labels"].to(device, non_blocking=True)

            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        word_spans=batch["word_spans"],
                        syllable_labels=syl_labels,
                        action_labels=act_labels,
                    )
                    loss = out["loss"] / args.grad_accum
            else:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    word_spans=batch["word_spans"],
                    syllable_labels=syl_labels,
                    action_labels=act_labels,
                )
                loss = out["loss"] / args.grad_accum

            loss.backward()
            running_loss += float(loss.item()) * args.grad_accum
            trained_steps += 1

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % args.save_every_steps == 0:
                _atomic_save_state(epoch, step, best_val_f05)
                print(f"  [Checkpoint] Saved atomic state at Epoch {epoch}, step {step}")

            if step % 100 == 0 or step == len(train_loader):
                avg_l = running_loss / max(trained_steps, 1)
                print(f"  Epoch {epoch}/{args.epochs} | Step {step}/{len(train_loader)} | Train Loss: {avg_l:.4f}")

        resume_step = 0

        # Validation loop
        model.eval()
        val_loss = 0.0
        correct_syl = 0
        total_syl = 0
        correct_act = 0
        total_act = 0
        val_inputs_str: List[str] = []
        val_targets_str: List[str] = []
        val_preds_str: List[str] = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                syl_labels = batch["syllable_labels"].to(device, non_blocking=True)
                act_labels = batch["action_labels"].to(device, non_blocking=True)

                if device == "cuda":
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        out = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            word_spans=batch["word_spans"],
                            syllable_labels=syl_labels,
                            action_labels=act_labels,
                        )
                else:
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        word_spans=batch["word_spans"],
                        syllable_labels=syl_labels,
                        action_labels=act_labels,
                    )

                val_loss += float(out["loss"].item())
                syl_pred = out["syllable_logits"].argmax(dim=-1)
                valid_s = syl_labels != -100
                correct_syl += int((syl_pred[valid_s] == syl_labels[valid_s]).sum().item())
                total_syl += int(valid_s.sum().item())

                act_pred = out["action_logits"].argmax(dim=-1)
                valid_a = act_labels != -100
                correct_act += int((act_pred[valid_a] == act_labels[valid_a]).sum().item())
                total_act += int(valid_a.sum().item())

                syl_pred_cpu = syl_pred.cpu().tolist()
                for inp_w, tgt_w, pred_ids in zip(batch["inp_words"], batch["tgt_words"], syl_pred_cpu):
                    dec_w = [
                        w_in if pred_ids[k] == KEEP_ID else vocab.get_syllable(pred_ids[k])
                        for k, w_in in enumerate(inp_w)
                    ]
                    val_inputs_str.append(" ".join(inp_w))
                    val_targets_str.append(" ".join(tgt_w))
                    val_preds_str.append(" ".join(dec_w))

        val_loss /= max(len(val_loader), 1)
        syl_acc = correct_syl / max(total_syl, 1)
        act_acc = correct_act / max(total_act, 1)
        val_metrics = compute_metrics(val_inputs_str, val_targets_str, val_preds_str, [])
        elapsed = time.perf_counter() - t0
        print(
            f"\n[Epoch {epoch}/{args.epochs} - {elapsed:.1f}s] "
            f"Val Loss: {val_loss:.4f} | F0.5: {val_metrics.f05*100:.2f}% | "
            f"Over-Corr: {val_metrics.over_correction_rate*100:.2f}% | "
            f"Syl Acc: {syl_acc*100:.2f}% | Action Gate Acc: {act_acc*100:.2f}%"
        )

        if val_metrics.f05 > best_val_f05:
            best_val_f05 = val_metrics.f05
            epochs_without_improve = 0
            model.save_checkpoint(args.output_dir, tokenizer, vocab)
            print(f"  -> Đã lưu best checkpoint (Val F0.5={best_val_f05*100:.2f}%) vào {args.output_dir}")
        else:
            epochs_without_improve += 1

        _atomic_save_state(epoch + 1, 0, best_val_f05)

        # Live contextual sanity check using the saved checkpoint
        if (args.output_dir / "virestore_weights.pt").exists():
            scorer = TrainedBamiBERTScorer(args.output_dir, device=device)
            norm = ViTelexNormalizer(candidate_generator=cand_gen, scorer=scorer)
            print("  --- Kiểm tra ngữ cảnh trực tiếp (Constrained BamiBERT-ViRestore) ---")
            for s in SANITY_CHECK_SENTENCES:
                res = norm.normalize(s, mode="preserve")
                print(f"    {s:<44} => {res.normalized} ({res.latency_ms:.1f} ms)")
            print()

        if args.patience > 0 and epochs_without_improve >= args.patience:
            print(f"[Early Stopping] Val F0.5 không cải thiện sau {args.patience} epoch liên tiếp — dừng huấn luyện.")
            break

    print(f"Huấn luyện hoàn tất! Best Validation F0.5: {best_val_f05*100:.2f}%")
    print(
        f"Chạy thử ngay:\n"
        f"  python scripts/demo_cli.py --scorer trained-bamibert --ckpt {args.output_dir} --interactive"
    )


if __name__ == "__main__":
    main()

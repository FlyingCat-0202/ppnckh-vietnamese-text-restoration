"""Memory-Efficient LoRA Fine-Tuning for Generative SLMs on RTX 4050 (6GB VRAM).

Supports TWO generative SLM families on the EXACT SAME Teencode-Preserving dataset
(`data/processed/train_preserve.jsonl`) for direct comparison against `BamiBERT-ViRestore`:
    1. Seq2Seq SLM (`--arch seq2seq`):
       - `vinai/bartpho-syllable` (~132M, recommended!)
       - `nrl-ai/vn-spell-correction-small` (~115M, fine-tune directly from Nôm-small!)
       - `VietAI/vit5-base` (~220M)
    2. Causal Decoder-Only SLM (`--arch causal`):
       - `Qwen/Qwen2.5-0.5B-Instruct` (~494M, very strong Vietnamese + English code-switching!)

Usage (RTX 4050 6GB VRAM):
    # Option A: Fine-tune BARTpho-syllable with LoRA (uses ~2.5 GB VRAM)
    python scripts/train_seq2seq_lora.py \
        --arch seq2seq \
        --model-id vinai/bartpho-syllable \
        --train-jsonl data/processed/train_preserve.jsonl \
        --eval-jsonl data/processed/val_preserve.jsonl \
        --output-dir checkpoints/bartpho-preserve-lora

    # Option B: Fine-tune Qwen2.5-0.5B-Instruct with LoRA (uses ~3.8 GB VRAM in BF16)
    python scripts/train_seq2seq_lora.py \
        --arch causal \
        --model-id Qwen/Qwen2.5-0.5B-Instruct \
        --train-jsonl data/processed/train_preserve.jsonl \
        --eval-jsonl data/processed/val_preserve.jsonl \
        --output-dir checkpoints/qwen05b-preserve-lora
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

SANITY_PROMPTS = [
    "t muon do xe",
    "m co bi ngu ko",
    "t di ngu day mai hoc som",
    "hnay t di an phor bod vs mn",
    "cau nay sua dduowck ko m",
    "toi nay t push code xong roi review PR nha",
]

CAUSAL_SYSTEM_PROMPT = (
    "Khôi phục dấu tiếng Việt và sửa lỗi gõ phím/Telex theo ngữ cảnh. "
    "BẮT BUỘC giữ nguyên teencode (t, m, ko, dc, mn, bt, ntn, hnay, vs...) và từ tiếng Anh."
)


def load_jsonl_pairs(path: Path) -> List[Dict[str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        tgt = item.get("target", item.get("target_casual", item.get("target_formal", "")))
        if item.get("input") and tgt:
            rows.append({"source": item["input"], "target": tgt})
    return rows


def train_seq2seq(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    train_rows = load_jsonl_pairs(args.train_jsonl)
    eval_rows = load_jsonl_pairs(args.eval_jsonl)
    print(f"[Seq2Seq LoRA] Train: {len(train_rows):,} | Eval: {len(eval_rows):,} | Model: {args.model_id}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )

    target_modules = ["q", "v", "k", "o"] if "t5" in args.model_id.lower() else ["q_proj", "v_proj", "k_proj", "out_proj"]
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def _preprocess(batch):
        inputs = [f"<preserve> {s}" for s in batch["source"]]
        model_inputs = tokenizer(inputs, max_length=128, truncation=True)
        labels = tokenizer(text_target=batch["target"], max_length=128, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_ds = Dataset.from_list(train_rows).map(_preprocess, batched=True, remove_columns=["source", "target"])
    eval_ds = Dataset.from_list(eval_rows).map(_preprocess, batched=True, remove_columns=["source", "target"])

    train_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        predict_with_generate=False,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )
    trainer.train()
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    # Live sanity test
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n--- Kiểm tra ngữ cảnh sau khi train (Seq2Seq LoRA) ---")
    for s in SANITY_PROMPTS:
        enc = tokenizer(f"<preserve> {s}", return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=96, num_beams=2)
        pred = tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        print(f"  {s:<44} => {pred}")


def train_causal_slm(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    train_rows = load_jsonl_pairs(args.train_jsonl)
    eval_rows = load_jsonl_pairs(args.eval_jsonl)
    print(f"[Causal SLM LoRA] Train: {len(train_rows):,} | Eval: {len(eval_rows):,} | Model: {args.model_id}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def _format_and_mask(row: Dict[str, str]):
        prompt_text = f"### Nhiệm vụ: {CAUSAL_SYSTEM_PROMPT}\n### Đầu vào: {row['source']}\n### Kết quả: "
        full_text = prompt_text + row["target"] + tokenizer.eos_token
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
        full_ids = tokenizer.encode(full_text, add_special_tokens=True, max_length=256, truncation=True)
        # Mask prompt tokens with -100 so loss is computed ONLY on the corrected Vietnamese output!
        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}

    train_ds = Dataset.from_list(train_rows).map(_format_and_mask, remove_columns=["source", "target"])
    eval_ds = Dataset.from_list(eval_rows).map(_format_and_mask, remove_columns=["source", "target"])

    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n--- Kiểm tra ngữ cảnh sau khi train (Causal SLM LoRA) ---")
    for s in SANITY_PROMPTS:
        prompt = f"### Nhiệm vụ: {CAUSAL_SYSTEM_PROMPT}\n### Đầu vào: {s}\n### Kết quả: "
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=64, do_sample=False)
        ans = tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"  {s:<44} => {ans}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Fine-tune Seq2Seq or Causal SLM with LoRA (RTX 4050 6GB)")
    parser.add_argument("--arch", choices=["seq2seq", "causal"], default="seq2seq")
    parser.add_argument("--model-id", type=str, default="vinai/bartpho-syllable")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/bartpho-preserve-lora"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    try:
        import peft  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Thiếu thư viện train (torch, transformers, peft, datasets).\n"
            "Tạo venv Python 3.11 và cài bằng: pip install -r requirements.txt"
        ) from exc

    if args.arch == "causal":
        train_causal_slm(args)
    else:
        train_seq2seq(args)


if __name__ == "__main__":
    main()

"""Sequential Benchmark: Single-Sentence v1 vs. Dialogue-Aware & Continual Style-Learning v2.

Evaluates 3 progressive configurations on `data/eval_v2_dialogue_style.jsonl` (directly runnable
on your trained `checkpoints/sailor2_1b_preserve_q4_k_m.gguf`!) to produce a publication-ready
comparison table for the NCKH paper:
    1. v1 Baseline (Single-Sentence Only, Static — ignores dialogue & user edits)
    2. v2 + Dialogue Context (Uses 3-5 prior chat turns, Static — no user style/post-edit learning)
    3. v2 Full (Dialogue Context + Contact Style + Online Post-Edit Learning — adapts sequentially
       as the user corrects mistakes on earlier turns!)

Usage:
    py -3.11 scripts/evaluate_v2_personalization.py --gguf checkpoints/sailor2_1b_preserve_q4_k_m.gguf
    py -3.11 scripts/evaluate_v2_personalization.py --stat
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contextual_scorer import ViTelexNormalizer
from src.evaluate import EvalSummary, compute_metrics
from src.personalized_normalizer import PersonalizedDialogueSLM
from src.user_style_memory import UserStyleMemory


def run_sequential_eval(
    rows: List[Dict[str, object]],
    base_fn: Callable[[str], str],
    enable_dialogue: bool,
    enable_style_and_online_learning: bool,
) -> Tuple[EvalSummary, List[Dict[str, str]]]:
    """Simulate a sequential user session across turns (measuring BEFORE-edit prediction!).

    Crucial methodological rigor for NCKH:
    At each turn `t`:
      1. First, the model predicts `y_hat` BEFORE seeing the gold answer `y_gold`.
      2. Metric is scored strictly on `y_hat` vs `y_gold` (zero data leakage!).
      3. ONLY AFTER scoring turn `t`, if `enable_style_and_online_learning=True`, the simulated
         user submits `y_gold` as their post-edit so the AI can learn for *future* turns `t+1..T`!
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        mem = UserStyleMemory(
            storage_path=Path(tmpdir) / "mem.json",
            replay_buffer_path=Path(tmpdir) / "replay.jsonl",
        )
        engine = PersonalizedDialogueSLM(
            base_predict_fn=base_fn,
            style_memory=mem,
            enable_dialogue_context=enable_dialogue,
            enable_style_memory=enable_style_and_online_learning,
        )

        inputs, targets, preds, lats = [], [], [], []
        logs = []

        for row in rows:
            inp = str(row["input"])
            tgt = str(row["target"])
            cid = str(row.get("contact_id", "ban_than"))
            ctx = [str(x) for x in row.get("dialogue_context", [])]

            # 1. Predict strictly BEFORE user feedback on this turn
            res = engine.suggest(inp, contact_id=cid, external_context=ctx)
            inputs.append(inp)
            targets.append(tgt)
            preds.append(res.final_output)
            lats.append(res.latency_ms)

            logs.append(
                {
                    "id": str(row.get("id", "")),
                    "category": str(row.get("category", "")),
                    "contact": cid,
                    "input": inp,
                    "pred": res.final_output,
                    "gold": tgt,
                    "match": "OK" if res.final_output == tgt else "MISS",
                }
            )

            # 2. Simulate user post-editing the output before sending -> Online Learning for future turns!
            if enable_style_and_online_learning:
                engine.commit_user_turn(
                    raw_input=inp,
                    ai_suggestion=res.final_output,
                    user_final_text=tgt,
                    contact_id=cid,
                    external_context=ctx,
                    persist=False,
                )

        summary = compute_metrics(inputs, targets, preds, lats)
        return summary, logs


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Evaluate v1 vs v2 Dialogue & Continual Personalization")
    parser.add_argument("--data", type=Path, default=Path("data/eval_v2_dialogue_style.jsonl"))
    parser.add_argument("--gguf", type=Path, default=Path("checkpoints/sailor2_1b_preserve_q4_k_m.gguf"))
    parser.add_argument("--stat", action="store_true", help="Use fast statistical base instead of GGUF")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.data.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not args.stat and args.gguf.exists():
        from llama_cpp import Llama

        print(f"[Benchmark] Đang nạp Sailor2 GGUF từ: {args.gguf}")
        llm = Llama(model_path=str(args.gguf), n_gpu_layers=-1, n_ctx=512, verbose=False)
        # Cache base single-sentence GGUF calls across the 3 configs so benchmark finishes 3x faster
        # while remaining 100% deterministic (temperature=0.0)!
        gguf_cache: Dict[str, str] = {}

        def base_fn(text: str) -> str:
            if text not in gguf_cache:
                out = llm(
                    f"[SỬA] {text.strip()}\n[KQ] ",
                    max_tokens=96,
                    temperature=0.0,
                    stop=["\n", "[SỬA]"],
                    echo=False,
                )
                gguf_cache[text] = out["choices"][0]["text"].strip()
            return gguf_cache[text]

        backbone_label = args.gguf.name
    else:
        norm = ViTelexNormalizer()
        base_fn = lambda s: norm.normalize(s, mode="preserve").normalized
        backbone_label = "ViTelex-Stat-Base"

    configs = [
        ("1. v1 Single-Sentence (Static)", False, False),
        ("2. v2 + Dialogue Context (3-5 turns)", True, False),
        ("3. v2 Full (+ UserStyleMemory & Online Post-Edit)", True, True),
    ]

    results = []
    all_logs = {}
    for name, use_dial, use_style in configs:
        summary, logs = run_sequential_eval(rows, base_fn, use_dial, use_style)
        results.append((name, summary))
        all_logs[name] = logs

    print(f"\n### Kết Quả Thực Nghiệm Cá Nhân Hóa & Ngữ Cảnh Hội Thoại (Backbone: `{backbone_label}`, N={len(rows)})\n")
    print("| Cấu hình hệ thống | Precision | Recall | **F0.5** | **ERR** | Exact Match (Case-Sensitive) | Over-Corr ↓ |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, s in results:
        logs = all_logs[name]
        case_exact = sum(1 for r in logs if r["pred"] == r["gold"]) / max(len(logs), 1)
        print(
            f"| {name} | {s.precision*100:.2f}% | {s.recall*100:.2f}% | "
            f"**{s.f05*100:.2f}%** | **{s.err*100:.2f}%** | **{case_exact*100:.2f}%** | "
            f"{s.over_correction_rate*100:.2f}% |"
        )

    print("\n--- So sánh chi tiết từng câu (v1 Static vs. v2 Full Continual Learning) ---")
    v1_logs = all_logs[configs[0][0]]
    v2_logs = all_logs[configs[2][0]]
    for r1, r2 in zip(v1_logs, v2_logs):
        if r1["pred"] != r2["pred"] or r2["pred"] != r2["gold"]:
            print(f"[{r2['id']} | {r2['contact']} | {r2['category']}]")
            print(f"  IN     : {r2['input']}")
            print(f"  v1 OUT : {r1['pred']}")
            print(f"  v2 OUT : {r2['pred']}")
            print(f"  GOLD   : {r2['gold']}")


if __name__ == "__main__":
    main()

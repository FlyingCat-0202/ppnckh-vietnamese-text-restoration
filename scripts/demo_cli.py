"""Interactive & Batch CLI Demo for ViTelex-SLM (Grammarly-style Vietnamese Normalizer).

Examples:
    python scripts/demo_cli.py
    python scripts/demo_cli.py --mode casual
    python scripts/demo_cli.py --eval data/sample_eval_casual_vn.jsonl
    python scripts/demo_cli.py --scorer bamibert --text "đi ăn phor bod ko mn"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python scripts/demo_cli.py` from D:\PPNCKH
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bamibert_model import TrainedBamiBERTScorer
from src.candidate_generator import VietnameseCandidateGenerator
from src.contextual_scorer import BamiBERTMLMScorer, StatisticalCollocationScorer, ViTelexNormalizer
from src.evaluate import evaluate_jsonl

DEMO_SENTENCES = [
    "t muon do xe",
    "m co bi ngu ko",
    "t di ngu day mai hoc som",
    "toi di gap ban",
    "hôm nay đi ăn phở bod ko",
    "t ăn phor bod vs mn",
    "câu này sửa dduowck ko bạn",
    "mô hình chuẩn hóa tieengd việt",
    "mai mk đi hcoj nhóm ở trường",
    "t ko bt làm bài này ntn",
    "hnay t ko dc zui lắm mn",
    "hom nay di an pho bo ko",
    "tối nay t push code xong rồi review PR nha",
]


def build_normalizer(scorer_name: str, model_id: str, ckpt_dir: str | None = None) -> ViTelexNormalizer:
    gen = VietnameseCandidateGenerator()
    if scorer_name == "trained-bamibert":
        if not ckpt_dir:
            raise SystemExit("Cần truyền --ckpt checkpoints/bamibert-virestore khi dùng --scorer trained-bamibert")
        scorer = TrainedBamiBERTScorer(ckpt_dir)
    elif scorer_name == "bamibert":
        scorer = BamiBERTMLMScorer(model_id=model_id)
    else:
        scorer = StatisticalCollocationScorer(lexicon=gen.lexicon)
    return ViTelexNormalizer(candidate_generator=gen, scorer=scorer)


def run_demo_cases(norm: ViTelexNormalizer, mode: str) -> None:
    print(f"\n=== ViTelex-SLM Real-Time Demo (mode={mode}) ===\n")
    for sent in DEMO_SENTENCES:
        res = norm.normalize(sent, mode=mode)
        print(f"IN  : {res.original}")
        print(f"OUT : {res.normalized}   [{res.latency_ms:.2f} ms]")
        if res.edits:
            for e in res.edits:
                print(
                    f"      * '{e.original}' -> '{e.replacement}' "
                    f"({e.channel}, conf={e.confidence:.2f}) | {e.explanation}"
                )
        else:
            print("      * (Không có chỉnh sửa — giữ nguyên câu sạch)")
        print()


def run_eval(norm: ViTelexNormalizer, dataset_path: Path, mode: str) -> None:
    overall, by_cat, details = evaluate_jsonl(
        dataset_path,
        predict_fn=lambda text, m: _predict_pair(norm, text, m),
        mode=mode,
    )
    print(f"\n=== Evaluation Report on {dataset_path.name} (mode={mode}, n={overall.num_sentences}) ===")
    print(f"  Precision           : {overall.precision * 100:6.2f}%")
    print(f"  Recall              : {overall.recall * 100:6.2f}%")
    print(f"  F0.5 (Primary GEC)  : {overall.f05 * 100:6.2f}%")
    print(f"  F1                  : {overall.f1 * 100:6.2f}%")
    print(f"  LAI Word Accuracy   : {overall.lai_word_acc * 100:6.2f}%")
    print(f"  Model Word Accuracy : {overall.model_word_acc * 100:6.2f}%")
    print(f"  ERR (ViLexNorm)     : {overall.err * 100:6.2f}%")
    print(f"  Exact Sentence Match: {overall.exact_match * 100:6.2f}%")
    print(f"  Over-Correction Rate: {overall.over_correction_rate * 100:6.2f}%  (Lower is better)")
    print(f"  Latency P50 / P95   : {overall.latency_p50_ms:.2f} ms / {overall.latency_p95_ms:.2f} ms")

    print("\n--- Breakdown by Error Category ---")
    print(f"{'Category':<22} {'N':>3} {'P%':>7} {'R%':>7} {'F0.5%':>7} {'ERR%':>7} {'OverCorr%':>10} {'P95(ms)':>8}")
    for cat, s in sorted(by_cat.items()):
        print(
            f"{cat:<22} {s.num_sentences:>3} {s.precision*100:>7.2f} {s.recall*100:>7.2f} "
            f"{s.f05*100:>7.2f} {s.err*100:>7.2f} {s.over_correction_rate*100:>10.2f} {s.latency_p95_ms:>8.2f}"
        )

    misses = [d for d in details if not d["exact"]]
    if misses:
        print(f"\n--- Error Analysis ({len(misses)} non-exact sentences) ---")
        for m in misses[:10]:
            print(f"  [{m['id']}|{m['category']}]")
            print(f"    IN  : {m['input']}")
            print(f"    PRED: {m['prediction']}")
            print(f"    GOLD: {m['target']}")


def _predict_pair(norm: ViTelexNormalizer, text: str, mode: str):
    res = norm.normalize(text, mode=mode)
    return res.normalized, res.latency_ms


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="ViTelex-SLM Demo & Quick Evaluator")
    parser.add_argument(
        "--mode",
        choices=["preserve", "casual", "formal"],
        default="preserve",
        help="'preserve' (default): giữ nguyên toàn bộ teencode; 'casual': giữ đại từ/slang; 'formal': chuẩn hóa hết.",
    )
    parser.add_argument("--scorer", choices=["stat", "bamibert", "trained-bamibert"], default="stat")
    parser.add_argument("--model-id", default="Qualcomm-AI-Research/BamiBERT")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to trained BamiBERT-ViRestore checkpoint.")
    parser.add_argument("--text", type=str, default=None, help="Normalize a single custom sentence.")
    parser.add_argument("--eval", type=Path, default=None, help="Run evaluation on a JSONL dataset.")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive REPL.")
    args = parser.parse_args()

    norm = build_normalizer(args.scorer, args.model_id, ckpt_dir=args.ckpt)

    if args.text:
        res = norm.normalize(args.text, mode=args.mode)
        print(f"IN  : {res.original}")
        print(f"OUT : {res.normalized} ({res.latency_ms:.2f} ms)")
        for e in res.edits:
            print(f"  * {e.original} -> {e.replacement} [{e.channel}, conf={e.confidence:.2f}] ({e.explanation})")
            print(f"    Candidates: {e.top_candidates}")
        return

    if args.eval:
        run_eval(norm, args.eval, mode=args.mode)
        return

    if args.interactive:
        print(f"ViTelex-SLM Interactive Mode (mode={args.mode}). Gõ 'exit' để thoát.")
        while True:
            try:
                line = input("\nNhập câu> ").strip()
            except EOFError:
                break
            if not line or line.lower() in ("exit", "quit"):
                break
            res = norm.normalize(line, mode=args.mode)
            print(f"Sửa ({res.latency_ms:.2f} ms): {res.normalized}")
            for e in res.edits:
                print(f"  - {e.original} -> {e.replacement} [{e.channel}, {e.explanation}]")
        return

    run_demo_cases(norm, mode=args.mode)


if __name__ == "__main__":
    main()

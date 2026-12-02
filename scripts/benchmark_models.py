"""Reproducible Benchmark & Ablation Runner for the NCKH Paper.

Runs standardized comparisons on any JSONL benchmark (sample_eval_casual_vn.jsonl,
ViLexNorm, VSEC) and prints a Markdown table ready to paste into the paper:
    1. Leave-As-Is (No-op baseline)
    2. Ablation: ViTelex-Stage1 w/o Reverse-Telex
    3. Ablation: ViTelex-Stage1 w/o QWERTY 2D Weighting
    4. Full ViTelex-Stage1 (Statistical Viterbi)
    5. Optional Neural Models (--include-neural):
       - ViTelex + BamiBERT MLM Reranker (Qualcomm-AI-Research/BamiBERT)
       - nrl-ai/vn-spell-correction-small (BARTpho-syllable 115M)
       - nrl-ai/vn-spell-correction-base  (ViT5-base 220M)

Usage:
    python scripts/benchmark_models.py --data data/sample_eval_casual_vn.jsonl
    python scripts/benchmark_models.py --data data/sample_eval_casual_vn.jsonl --include-neural
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.candidate_generator import VietnameseCandidateGenerator
from src.contextual_scorer import (
    BamiBERTMLMScorer,
    Seq2SeqFallbackAdapter,
    StatisticalCollocationScorer,
    ViTelexNormalizer,
)
from src.evaluate import EvalSummary, evaluate_jsonl


def _wrap_normalizer(norm: ViTelexNormalizer):
    def _fn(text: str, mode: str) -> Tuple[str, float]:
        res = norm.normalize(text, mode=mode)
        return res.normalized, res.latency_ms
    return _fn


def _wrap_seq2seq(adapter: Seq2SeqFallbackAdapter):
    def _fn(text: str, _mode: str) -> Tuple[str, float]:
        t0 = time.perf_counter()
        out = adapter.correct(text)
        return out, (time.perf_counter() - t0) * 1000.0
    return _fn


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Run NCKH Benchmark & Ablation Study")
    parser.add_argument("--data", type=Path, default=Path("data/sample_eval_casual_vn.jsonl"))
    parser.add_argument("--mode", choices=["formal", "casual"], default="formal")
    parser.add_argument(
        "--include-neural",
        action="store_true",
        help="Also benchmark BamiBERT MLM reranker and nrl-ai/vn-spell-correction-small (downloads HF weights).",
    )
    args = parser.parse_args()

    systems: List[Tuple[str, object]] = [
        ("Leave-As-Is (Baseline)", lambda text, _m: (text, 0.0)),
        (
            "Ablation: w/o Reverse-Telex",
            _wrap_normalizer(
                ViTelexNormalizer(
                    candidate_generator=VietnameseCandidateGenerator(enable_reverse_telex=False),
                )
            ),
        ),
        (
            "Ablation: w/o QWERTY Weights",
            _wrap_normalizer(
                ViTelexNormalizer(
                    candidate_generator=VietnameseCandidateGenerator(enable_qwerty_weights=False),
                )
            ),
        ),
        (
            "ViTelex-Stage1 (Full Stat)",
            _wrap_normalizer(ViTelexNormalizer()),
        ),
    ]

    if args.include_neural:
        print("Loading neural baselines (BamiBERT & nrl-ai/vn-spell-correction-small)...")
        bami_scorer = BamiBERTMLMScorer("Qualcomm-AI-Research/BamiBERT")
        systems.append(
            (
                "ViTelex + BamiBERT (102M)",
                _wrap_normalizer(ViTelexNormalizer(scorer=bami_scorer)),
            )
        )
        nom_small = Seq2SeqFallbackAdapter("nrl-ai/vn-spell-correction-small")
        systems.append(("nrl-ai Nom-small (115M)", _wrap_seq2seq(nom_small)))

    rows: List[Tuple[str, EvalSummary]] = []
    for name, fn in systems:
        summary, _, _ = evaluate_jsonl(args.data, predict_fn=fn, mode=args.mode)
        rows.append((name, summary))

    print(f"\n### Benchmark Results on `{args.data.name}` (mode=`{args.mode}`)\n")
    print("| Hệ thống | Precision | Recall | **F0.5** | **ERR** | Exact Match | Over-Corr ↓ | Latency P95 (ms) ↓ |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, s in rows:
        print(
            f"| {name} | {s.precision*100:.2f}% | {s.recall*100:.2f}% | "
            f"**{s.f05*100:.2f}%** | **{s.err*100:.2f}%** | {s.exact_match*100:.2f}% | "
            f"{s.over_correction_rate*100:.2f}% | {s.latency_p95_ms:.2f} |"
        )


if __name__ == "__main__":
    main()

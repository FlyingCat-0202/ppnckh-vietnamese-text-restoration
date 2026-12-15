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
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.candidate_generator import VietnameseCandidateGenerator
from src.contextual_scorer import (
    BamiBERTMLMScorer,
    CONVERSATIONAL_BIGRAMS,
    Seq2SeqFallbackAdapter,
    StatisticalCollocationScorer,
    ViTelexNormalizer,
)
from src.evaluate import EvalSummary, evaluate_jsonl
from src.vietnamese_phonology import normalize_nfc


def _load_clean_corpus_lines(path: Path) -> List[str]:
    lines: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        if path.suffix.lower() == ".jsonl":
            rec = json.loads(raw)
            tgt = rec.get("target") or rec.get("target_formal") or rec.get("target_casual")
            if isinstance(tgt, str) and tgt.strip():
                lines.append(tgt.strip())
        else:
            lines.append(raw)
    return lines


def _check_curated_bigram_leakage(dataset_path: Path, mode: str) -> Tuple[int, int]:
    """Count unique target bigrams in `dataset_path` that also appear in hardcoded `CONVERSATIONAL_BIGRAMS`."""
    target_key = "target_casual" if mode == "casual" else "target_formal"
    eval_bigrams = set()
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tgt = row.get(target_key, row.get("target", ""))
        toks = [w for w in normalize_nfc(tgt.lower()).split() if w.isalpha()]
        for i in range(len(toks) - 1):
            eval_bigrams.add((toks[i], toks[i + 1]))
    hits = sum(1 for bg in eval_bigrams if bg in CONVERSATIONAL_BIGRAMS)
    return hits, len(eval_bigrams)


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
    parser.add_argument(
        "--no-curated-bigrams",
        action="store_true",
        help="Disable hand-curated CONVERSATIONAL_BIGRAMS in the statistical baseline to avoid eval-set overfit.",
    )
    parser.add_argument(
        "--train-corpus",
        type=Path,
        default=None,
        help="Optional clean training .txt/.jsonl file to fit data-driven bigrams instead of hardcoded bigrams.",
    )
    args = parser.parse_args()

    stat_bigrams: Optional[Dict[Tuple[str, str], float]] = None
    use_curated = not args.no_curated_bigrams
    if args.train_corpus is not None:
        corpus_sents = _load_clean_corpus_lines(args.train_corpus)
        stat_scorer_template = StatisticalCollocationScorer.from_corpus(corpus_sents)
        stat_bigrams = stat_scorer_template.bigrams
        use_curated = False
        print(f"[Corpus Bigrams] Học {len(stat_bigrams):,} bigram từ {args.train_corpus} (tắt bảng viết tay).")
    elif use_curated:
        hits, total_bg = _check_curated_bigram_leakage(args.data, args.mode)
        if total_bg > 0 and (hits / total_bg) >= 0.25:
            print(
                f"[Cảnh báo Overfit/Leakage] {hits}/{total_bg} ({hits/total_bg*100:.1f}%) bigram trong "
                f"`{args.data.name}` trùng bảng viết tay CONVERSATIONAL_BIGRAMS!\n"
                "  -> Kết quả bản Stat bên dưới chỉ dùng làm smoke-test; cho bài báo hãy chạy với "
                "`--no-curated-bigrams` hoặc `--train-corpus <train.jsonl>` và đánh giá trên tập test mù."
            )

    def _make_stat_scorer() -> StatisticalCollocationScorer:
        return StatisticalCollocationScorer(bigrams=stat_bigrams, use_curated_bigrams=use_curated)

    systems: List[Tuple[str, object]] = [
        ("Leave-As-Is (Baseline)", lambda text, _m: (text, 0.0)),
        (
            "Ablation: w/o Reverse-Telex",
            _wrap_normalizer(
                ViTelexNormalizer(
                    candidate_generator=VietnameseCandidateGenerator(enable_reverse_telex=False),
                    scorer=_make_stat_scorer(),
                )
            ),
        ),
        (
            "Ablation: w/o QWERTY Weights",
            _wrap_normalizer(
                ViTelexNormalizer(
                    candidate_generator=VietnameseCandidateGenerator(enable_qwerty_weights=False),
                    scorer=_make_stat_scorer(),
                )
            ),
        ),
        (
            "ViTelex-Stage1 (Full Stat)",
            _wrap_normalizer(ViTelexNormalizer(scorer=_make_stat_scorer())),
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

"""Download Real Vietnamese Conversational Corpora & Build Teencode-Preserving Training Data.

Automatically pulls real Vietnamese daily chat / social media / feedback corpora from
Hugging Face (`uitnlp/vietnamese_students_feedback`, `tarudesu/ViCTSD`, `visolex/ViHSD`,
`SEACrowd/vilexnorm`) and/or your own `.txt` files, then generates 1-to-1 aligned
Teencode-Preserving training & validation JSONL files:

    Example generated training pairs:
        {"input": "t muon do xe o day",       "target": "t muốn đỗ xe ở đây"}
        {"input": "m co bi ngu ko",           "target": "m có bị ngu ko"}
        {"input": "hnay t an pho bod vs mn",  "target": "hnay t ăn phở bò vs mn"}
        {"input": "t di ngu day mai hoc som", "target": "t đi ngủ đây mai học sớm"}

Usage:
    # Full download from Hugging Face (recommended, ~40,000-150,000 pairs!)
    python scripts/prepare_training_data.py --out-dir data/processed --views-per-sentence 3

    # Add your own custom chat / subtitle / Facebook comment text file (1 sentence/line)
    python scripts/prepare_training_data.py --custom-txt my_chat.txt --out-dir data/processed

    # Quick offline dry-run (no internet required, uses built-in seed corpus)
    python scripts/prepare_training_data.py --offline-demo --out-dir data/processed_demo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.synthetic_dataset import DEFAULT_CLEAN_SEEDS, make_teencode_preserving_pair
from src.vietnamese_phonology import normalize_nfc, strip_all_diacritics

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ALLOWED_CLEAN_RE = re.compile(r"[^0-9A-Za-zÀ-ỹà-ỹĐđ\s]")


def clean_sentence_for_training(raw: str) -> Optional[str]:
    """Clean a raw Vietnamese social/chat sentence and verify it is properly accented Vietnamese."""
    s = normalize_nfc(raw.strip())
    s = _URL_RE.sub(" ", s)
    # Strip punctuation so words align cleanly 1-to-1 without attached commas/periods
    s = _ALLOWED_CLEAN_RE.sub(" ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip().lower()
    if not s:
        return None

    words = s.split()
    if not (3 <= len(words) <= 44):
        return None

    # Require enough Vietnamese diacritics so we do NOT treat already-unaccented comments as clean ground truth!
    alpha_words = [w for w in words if w.isalpha()]
    if len(alpha_words) < 3:
        return None
    accented = sum(1 for w in alpha_words if not w.isascii())
    if (accented / len(alpha_words)) < 0.30:
        return None

    return " ".join(words)


def load_hf_vietnamese_corpora(max_per_source: int = 25000) -> List[str]:
    """Fetch clean Vietnamese conversational/social sentences from open Hugging Face datasets."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Thiếu thư viện `datasets`. Cài đặt bằng lệnh:\n"
            "  pip install datasets\n"
            "Hoặc chạy thử offline bằng: python scripts/prepare_training_data.py --offline-demo"
        ) from exc

    # (hf_repo, config_name, splits, candidate_text_columns)
    sources = [
        ("uitnlp/vietnamese_students_feedback", None, ("train", "validation"), ("sentence", "text")),
        ("tarudesu/ViCTSD", None, ("train", "validation"), ("Comment", "comment", "text")),
        ("visolex/ViHSD", None, ("train", "dev"), ("free_text", "text", "comment")),
        ("huyleit/vietnamese-social-moderation", None, ("train",), ("text", "clean_text", "comment")),
        ("vanhai123/vietnamese-social-comments", None, ("train",), ("text", "comment", "content")),
        ("SEACrowd/vilexnorm", "vilexnorm_source", ("train", "validation"), ("normalized", "target", "text")),
    ]

    collected: List[str] = []
    for repo, cfg, splits, text_cols in sources:
        print(f"[Data] Đang tải {repo} ...")
        source_count = 0
        try:
            ds_dict = load_dataset(repo, cfg, trust_remote_code=True) if cfg else load_dataset(repo)
        except Exception as err:
            print(f"  [Bỏ qua] Không tải được {repo}: {err}")
            continue

        for split in splits:
            if split not in ds_dict:
                continue
            ds = ds_dict[split]
            col_name = next((c for c in text_cols if c in ds.column_names), None)
            if col_name is None:
                continue
            for row in ds:
                raw_txt = row.get(col_name)
                if not isinstance(raw_txt, str):
                    continue
                # Split multi-sentence comments into individual clean lines
                for part in re.split(r"[.!?\n;]+", raw_txt):
                    cleaned = clean_sentence_for_training(part)
                    if cleaned:
                        collected.append(cleaned)
                        source_count += 1
                        if source_count >= max_per_source:
                            break
                if source_count >= max_per_source:
                    break
            if source_count >= max_per_source:
                break
        print(f"  -> Thu được {source_count:,} câu tiếng Việt sạch có dấu từ {repo}")

    return collected


def load_custom_text_files(paths: Sequence[Path]) -> List[str]:
    sentences: List[str] = []
    for p in paths:
        if not p.exists():
            print(f"[Cảnh báo] Không tìm thấy file: {p}")
            continue
        raw_lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in raw_lines:
            for part in re.split(r"[.!?\n;]+", line):
                cleaned = clean_sentence_for_training(part)
                if cleaned:
                    sentences.append(cleaned)
    return sentences


def load_excluded_eval_sentences(paths: Sequence[Path]) -> List[str]:
    """Load clean target/input sentences from held-out eval JSONL/TXT files to prevent leakage."""
    sentences: List[str] = []
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            if p.suffix.lower() == ".jsonl":
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for key in ("target", "target_formal", "target_casual", "input"):
                    val = rec.get(key)
                    if isinstance(val, str):
                        cleaned = clean_sentence_for_training(val)
                        if cleaned:
                            sentences.append(cleaned)
            else:
                cleaned = clean_sentence_for_training(line)
                if cleaned:
                    sentences.append(cleaned)
    return sentences


def _ascii_ngrams(sentence: str, n: int = 4) -> Set[Tuple[str, ...]]:
    words = strip_all_diacritics(sentence).split()
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def filter_eval_leakage(
    clean_sentences: Sequence[str],
    excluded_sentences: Sequence[str],
    ngram_n: int = 4,
    max_ngram_overlap: float = 0.50,
) -> Tuple[List[str], int]:
    """Remove exact, diacritic-insensitive, and high n-gram overlap near-duplicates of held-out eval sets."""
    if not excluded_sentences:
        return list(clean_sentences), 0

    excl_exact: Set[str] = set(excluded_sentences)
    excl_ascii: Set[str] = {strip_all_diacritics(s) for s in excluded_sentences}
    excl_ngrams: Set[Tuple[str, ...]] = set()
    for s in excluded_sentences:
        excl_ngrams.update(_ascii_ngrams(s, n=ngram_n))

    kept: List[str] = []
    removed = 0
    for s in clean_sentences:
        s_asc = strip_all_diacritics(s)
        if s in excl_exact or s_asc in excl_ascii:
            removed += 1
            continue
        cand_ng = _ascii_ngrams(s, n=ngram_n)
        if cand_ng and excl_ngrams:
            overlap = len(cand_ng.intersection(excl_ngrams)) / len(cand_ng)
            if overlap >= max_ngram_overlap:
                removed += 1
                continue
        kept.append(s)

    return kept, removed


def build_datasets(
    clean_sentences: Sequence[str],
    out_dir: Path,
    views_per_sentence: int = 3,
    val_ratio: float = 0.08,
    seed: int = 42,
) -> Tuple[Path, Path, int, int]:
    """Deduplicate clean pool, split cleanly without leakage, and generate noisy<->target JSONL."""
    # Deduplicate preserving order
    seen: Set[str] = set()
    unique_clean: List[str] = []
    for s in clean_sentences:
        if s not in seen:
            seen.add(s)
            unique_clean.append(s)

    rng = random.Random(seed)
    rng.shuffle(unique_clean)

    # Split at the clean-sentence level so NO validation sentence leaks into training!
    n_val_clean = max(1, int(len(unique_clean) * val_ratio))
    val_clean = unique_clean[:n_val_clean]
    train_clean = unique_clean[n_val_clean:]
    if not train_clean:
        train_clean = val_clean

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_preserve.jsonl"
    val_path = out_dir / "val_preserve.jsonl"

    def _write_split(pool: Sequence[str], path: Path, views: int) -> int:
        count = 0
        with path.open("w", encoding="utf-8") as f:
            for sent in pool:
                sent_hash = hashlib.md5(sent.encode("utf-8")).hexdigest()[:8]
                for v in range(views):
                    inp, tgt, c_mode = make_teencode_preserving_pair(sent, rng)
                    # Guarantee exact 1-to-1 word alignment for BamiBERT token-level training
                    if len(inp.split()) != len(tgt.split()):
                        continue
                    rec = {
                        "id": f"{sent_hash}_v{v}",
                        "input": inp,
                        "target": tgt,
                        "corruption_mode": c_mode,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    count += 1
        return count

    n_train = _write_split(train_clean, train_path, views=views_per_sentence)
    n_val = _write_split(val_clean, val_path, views=max(1, min(2, views_per_sentence)))
    return train_path, val_path, n_train, n_val


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Prepare Teencode-Preserving Vietnamese Training Data")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--views-per-sentence", type=int, default=3, help="Noisy views per clean sentence.")
    parser.add_argument("--max-per-source", type=int, default=25000)
    parser.add_argument("--custom-txt", type=Path, nargs="*", default=[], help="Extra clean Vietnamese .txt files.")
    parser.add_argument(
        "--exclude-jsonl",
        type=Path,
        nargs="*",
        default=[Path("data/sample_eval_casual_vn.jsonl"), Path("data/eval_v2_dialogue_style.jsonl")],
        help="Held-out eval JSONL/TXT files whose exact & near-duplicate sentences are stripped from train/val.",
    )
    parser.add_argument("--offline-demo", action="store_true", help="Skip HF downloads and use built-in seeds.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pool: List[str] = []
    if args.custom_txt:
        extra = load_custom_text_files(args.custom_txt)
        print(f"[Data] Thu được {len(extra):,} câu từ file custom.")
        pool.extend(extra)

    if not args.offline_demo:
        hf_sents = load_hf_vietnamese_corpora(max_per_source=args.max_per_source)
        pool.extend(hf_sents)
    else:
        print("[Data] Chế độ --offline-demo: dùng tập hạt giống nội bộ để test pipeline.")
        for s in DEFAULT_CLEAN_SEEDS:
            cleaned = clean_sentence_for_training(s)
            if cleaned:
                pool.append(cleaned)

    # Strip exact & near-duplicate overlap with held-out evaluation sets before splitting
    if not args.offline_demo and args.exclude_jsonl:
        excluded = load_excluded_eval_sentences(args.exclude_jsonl)
        pool, n_dropped = filter_eval_leakage(pool, excluded)
        if n_dropped > 0:
            print(f"[Anti-Leakage] Đã loại bỏ {n_dropped:,} câu trùng/gần trùng với tập eval giữ lại.")

    if not pool:
        raise SystemExit("Không thu được câu tiếng Việt sạch nào để tạo tập huấn luyện.")

    train_path, val_path, n_train, n_val = build_datasets(
        pool,
        out_dir=args.out_dir,
        views_per_sentence=args.views_per_sentence,
        seed=args.seed,
    )
    print(f"\n=== Hoàn tất tạo dữ liệu Teencode-Preserving ===")
    print(f"  Train: {n_train:,} mẫu -> {train_path}")
    print(f"  Val  : {n_val:,} mẫu -> {val_path}")
    print("\nVí dụ 5 mẫu đầu trong train_preserve.jsonl:")
    for line in train_path.read_text(encoding="utf-8").splitlines()[:5]:
        rec = json.loads(line)
        print(f"  [{rec['corruption_mode']:<11}] IN: {rec['input']}  ==>  TGT: {rec['target']}")


if __name__ == "__main__":
    main()

"""Realistic Vietnamese Casual Chat & Telex Noise Synthetic Dataset Generator.

Generates clean <-> noisy parallel training/evaluation JSONL pairs with fine-grained
per-token error taxonomy labels:
    - telex_qwerty_sub   (e.g. 'bò' -> 'bod', 'được' -> 'dduowck', 'tiếng' -> 'tieengd')
    - telex_transposition(e.g. 'học' -> 'hcoj')
    - telex_omission     (e.g. 'phở' -> 'phor')
    - raw_telex_ime_off  (e.g. 'bò' -> 'bof', 'tiếng' -> 'tieengs')
    - missing_diacritic  (e.g. 'hôm nay' -> 'hom nay')
    - regional_tone/onset(e.g. 'sửa' -> 'sữa', 'xinh' -> 'sinh')
    - teencode_injection (e.g. 'không' -> 'ko', 'biết' -> 'bt', 'như thế nào' -> 'ntn')

Usage:
    python -m src.synthetic_dataset --output data/synthetic_train_sample.jsonl --num-samples 200
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .qwerty_noise import (
    simulate_missing_diacritic,
    simulate_regional_error,
    simulate_telex_slip,
)
from .teencode_lexicon import (
    CANONICAL_TO_TEENCODE,
    PRESERVED_TEENCODE_TOKENS,
    PROTECTED_CODE_SWITCH_WORDS,
)
from .vietnamese_phonology import is_valid_vietnamese_syllable, normalize_nfc, strip_all_diacritics

# Multi-word phrase -> teencode replacements applied before token-level corruption
PHRASE_TEENCODE_MAP: Dict[str, List[str]] = {
    "như thế nào": ["ntn"],
    "mọi người": ["mn", "mng"],
    "bình thường": ["bt", "bth", "bthg"],
    "bài tập": ["bt"],
    "không biết": ["kbt", "ko bt"],
    "hôm nay": ["hnay"],
    "hôm qua": ["hqua"],
    "bây giờ": ["bjo", "bgio", "bh"],
    "bao giờ": ["bh"],
    "nhưng mà": ["nhma", "nma"],
    "người ta": ["ngta", "nta"],
    "sinh viên": ["sv"],
    "giảng viên": ["gv"],
    "công ty": ["cty"],
    "điện thoại": ["đt", "dt"],
    "thời gian": ["tg", "tgian"],
    "gia đình": ["gd", "gđ"],
    "trà sữa": ["ts"],
    "cà phê": ["cf"],
    "xin lỗi": ["xl"],
    "chuyển khoản": ["ck"],
    "đăng ký": ["đk", "dk"],
    "nhắn tin": ["nt"],
}

# Built-in seed clean conversational Vietnamese corpus (used when no external text file is passed)
DEFAULT_CLEAN_SEEDS: List[str] = [
    "Hôm nay tôi đi ăn phở bò với mọi người nha",
    "Mày biết làm bài tập này như thế nào không",
    "Tôi không biết chuyện này có được không nữa",
    "Hôm nay mình thấy bình thường thôi không vui cũng không buồn",
    "Tối nay tôi push code xong rồi review PR nha deadline gấp quá",
    "Mai bạn có đi học nhóm ở trường không",
    "Tôi đang đi học bài với bạn ở quán cà phê",
    "Đề tài nghiên cứu khoa học về chuẩn hóa văn bản tiếng Việt rất thú vị",
    "Bạn chuyển khoản cho mình tiền trà sữa hôm qua nhé",
    "Mình đã đăng ký môn học kỳ này xong rồi",
    "Mọi người ăn cơm trưa chưa chiều nay đi uống trà sữa không",
    "Xin lỗi mọi người hôm nay mình tới trễ một chút vì trời mưa to quá",
    "Cảm ơn bạn nhiều lắm mình đã sửa lỗi xong rồi",
    "Đừng quên nộp báo cáo đồ án trước cuối tuần nha",
    "Hôm qua tôi ăn bún bò ngon quá trời luôn",
    "Chiều nay bạn có rảnh không đi uống cà phê với tôi nhé",
    "Mô hình ngôn ngữ nhỏ cần chạy nhanh và tiết kiệm chi phí hơn nhiều",
    "Người Việt hay gõ nhầm phím khi nhắn tin nhanh trên điện thoại",
    "Tôi nghĩ giải pháp này rất hợp lý và đơn giản để triển khai thực tế",
    "Mình vừa chạy thử nghiệm xong kết quả rất chính xác",
    "Tao muốn đỗ xe ở trước cổng trường một chút",
    "Mày có bị ngu không mà làm kiểu đó",
    "Tôi đi ngủ đây mai phải dậy sớm đi học",
    "Chỗ này có bãi đỗ xe máy không bạn",
    "Đừng quên đi đổ xăng trước khi về nhà nha",
    "Hôm nay buồn ngủ quá không học nổi nữa rồi",
]

# Word-level standard -> teencode substitutions used to keep teencode IDENTICAL in BOTH input & target!
PRESERVE_WORD_TEENCODE_MAP: Dict[str, List[str]] = {
    "tôi": ["t"],
    "tao": ["t"],
    "mày": ["m"],
    "mình": ["mk", "mik"],
    "không": ["ko", "k", "hok"],
    "được": ["dc", "đc"],
    "cũng": ["cx"],
    "rồi": ["r"],
    "với": ["vs"],
    "gì": ["j"],
    "nhưng": ["nhg"],
    "chưa": ["chx"],
    "biết": ["bt"],
    "trước": ["trc"],
    "trong": ["trg"],
    "làm": ["lm"],
    "vui": ["zui"],
    "quá": ["wa"],
    "luôn": ["lun"],
    "nhiều": ["nhìu"],
}


def make_teencode_preserving_pair(
    clean_sentence: str,
    rng: random.Random,
    teencode_prob: float = 0.55,
    mode_weights: Tuple[float, float, float, float] = (0.45, 0.35, 0.10, 0.10),
) -> Tuple[str, str, str]:
    """Create a 1-to-1 word-aligned (noisy_input, target_preserve, corruption_mode) pair.

    CRITICAL DESIGN FOR TEENCODE-PRESERVING AI TRAINING:
    1. First, inject teencode into BOTH `input` AND `target` (e.g. 'tao muốn đỗ xe' -> base 't muốn đỗ xe',
       'mày có bị ngu không' -> base 'm có bị ngu ko').
       Because teencode stays identical in both sides, the neural SLM learns:
         - NEVER overwrite teencode ('t' -> 't', 'm' -> 'm', 'ko' -> 'ko', 'mn' -> 'mn')
         - STILL deeply understand sentence context *around* teencode ('do xe' -> 'đỗ xe', 'bi ngu' -> 'bị ngu')!
    2. Second, corrupt ONLY the remaining normal Vietnamese words in `input`:
         - 'unaccented' : strip diacritics from normal words (45%)
         - 'telex_mixed': inject Telex QWERTY slips / transpositions / omissions + partial unaccented (35%)
         - 'regional'   : regional tone/onset swaps (10%)
         - 'clean'      : hard negative with 0 errors to suppress over-correction (10%)
    """
    text = normalize_nfc(clean_sentence.strip().lower())
    # Step 1: Multi-word phrase -> teencode applied to BOTH input and target (keeps 1-to-1 word alignment!)
    if rng.random() < teencode_prob:
        phrases = list(PHRASE_TEENCODE_MAP.keys())
        rng.shuffle(phrases)
        for phrase in phrases:
            # Word-boundary-safe replacement
            padded = f" {text} "
            needle = f" {phrase} "
            if needle in padded and rng.random() < 0.45:
                tc = rng.choice(PHRASE_TEENCODE_MAP[phrase])
                text = padded.replace(needle, f" {tc} ", 1).strip()

    base_tokens = [tok for tok in text.split() if tok]
    target_tokens: List[str] = []
    protected_mask: List[bool] = []

    # Step 2: Single-word teencode injection applied to BOTH input and target
    for tok in base_tokens:
        if tok in PRESERVED_TEENCODE_TOKENS or tok in PROTECTED_CODE_SWITCH_WORDS:
            target_tokens.append(tok)
            protected_mask.append(True)
        elif tok in PRESERVE_WORD_TEENCODE_MAP and rng.random() < (teencode_prob * 0.65):
            tc = rng.choice(PRESERVE_WORD_TEENCODE_MAP[tok])
            target_tokens.append(tc)
            protected_mask.append(True)
        else:
            target_tokens.append(tok)
            protected_mask.append(False)

    # Step 3: Corrupt ONLY non-teencode normal Vietnamese tokens in `input`
    corr_mode = rng.choices(
        ["unaccented", "telex_mixed", "regional", "clean"],
        weights=list(mode_weights),
        k=1,
    )[0]

    input_tokens: List[str] = []
    for tok, is_keep in zip(target_tokens, protected_mask):
        if is_keep or corr_mode == "clean" or not is_valid_vietnamese_syllable(tok):
            input_tokens.append(tok)
            continue

        if corr_mode == "unaccented":
            # Full unaccented chat (with small chance of simultaneous Telex typo!)
            if rng.random() < 0.08:
                mut, _ = simulate_telex_slip(tok, rng)
                input_tokens.append(mut)
            else:
                input_tokens.append(strip_all_diacritics(tok))
        elif corr_mode == "telex_mixed":
            r = rng.random()
            if r < 0.28:
                mut, _ = simulate_telex_slip(tok, rng)
                input_tokens.append(mut)
            elif r < 0.58:
                input_tokens.append(strip_all_diacritics(tok))
            else:
                input_tokens.append(tok)
        else:  # regional
            if rng.random() < 0.35:
                mut, _ = simulate_regional_error(tok, rng)
                input_tokens.append(mut)
            else:
                input_tokens.append(tok)

    return " ".join(input_tokens), " ".join(target_tokens), corr_mode


def corrupt_sentence(
    clean_sentence: str,
    rng: random.Random,
    noise_rate: float = 0.28,
    full_unaccented_prob: float = 0.15,
    teencode_prob: float = 0.35,
) -> Tuple[str, List[Dict[str, str]]]:
    """Corrupt a clean Vietnamese sentence with realistic casual chat & Telex noise."""
    text = normalize_nfc(clean_sentence.strip())
    error_log: List[Dict[str, str]] = []

    # Step 1: Optional multi-word phrase teencode injection
    working_lower = text.lower()
    if rng.random() < teencode_prob:
        phrases = list(PHRASE_TEENCODE_MAP.keys())
        rng.shuffle(phrases)
        for phrase in phrases:
            if phrase in working_lower and rng.random() < 0.55:
                tc = rng.choice(PHRASE_TEENCODE_MAP[phrase])
                working_lower = working_lower.replace(phrase, tc, 1)
                error_log.append({"clean": phrase, "noisy": tc, "type": "teencode_phrase"})

    tokens = working_lower.split()
    noisy_tokens: List[str] = []

    # Option A: Full unaccented typing (very common when messaging quickly!)
    strip_whole = rng.random() < full_unaccented_prob

    for tok in tokens:
        if tok in PROTECTED_CODE_SWITCH_WORDS or not tok.isalpha():
            noisy_tokens.append(tok)
            continue

        if strip_whole and is_valid_vietnamese_syllable(tok):
            corrupted, err_type = simulate_missing_diacritic(tok, rng)
            if corrupted != tok:
                error_log.append({"clean": tok, "noisy": corrupted, "type": err_type})
            # Even when typing unaccented, occasionally add a Telex/teencode error
            if tok in CANONICAL_TO_TEENCODE and rng.random() < 0.35:
                tc = rng.choice(CANONICAL_TO_TEENCODE[tok])
                error_log.append({"clean": tok, "noisy": tc, "type": "teencode_word"})
                noisy_tokens.append(tc)
            else:
                noisy_tokens.append(corrupted)
            continue

        # Token-level stochastic noise
        if rng.random() < noise_rate and is_valid_vietnamese_syllable(tok):
            channels = ["telex", "teencode", "diacritic", "regional"]
            weights = [0.45, 0.25, 0.20, 0.10]
            choice = rng.choices(channels, weights=weights, k=1)[0]

            if choice == "teencode" and tok in CANONICAL_TO_TEENCODE:
                tc = rng.choice(CANONICAL_TO_TEENCODE[tok])
                error_log.append({"clean": tok, "noisy": tc, "type": "teencode_word"})
                noisy_tokens.append(tc)
                continue

            if choice == "telex":
                corrupted, err_type = simulate_telex_slip(tok, rng)
            elif choice == "diacritic":
                corrupted, err_type = simulate_missing_diacritic(tok, rng)
            else:
                corrupted, err_type = simulate_regional_error(tok, rng)

            if corrupted != tok:
                error_log.append({"clean": tok, "noisy": corrupted, "type": err_type})
                noisy_tokens.append(corrupted)
            else:
                noisy_tokens.append(tok)
        else:
            noisy_tokens.append(tok)

    return " ".join(noisy_tokens), error_log


def generate_synthetic_jsonl(
    seeds: Sequence[str],
    output_path: Path,
    num_samples: int = 200,
    seed: int = 42,
) -> int:
    """Generate a JSONL synthetic dataset ready for training/evaluation."""
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", encoding="utf-8") as f:
        for idx in range(num_samples):
            clean = seeds[idx % len(seeds)]
            # Keep ~10% clean hard-negative samples (zero corruption) to train anti-over-correction!
            if idx % 10 == 0:
                noisy, errors = clean.lower(), []
                is_hard_neg = True
            else:
                noisy, errors = corrupt_sentence(clean, rng)
                is_hard_neg = False

            record = {
                "id": f"syn_{idx:05d}",
                "input": noisy,
                "target_formal": clean.lower(),
                "is_hard_negative": is_hard_neg,
                "errors": errors,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Vietnamese Telex/Chat training data.")
    parser.add_argument("--input-txt", type=Path, default=None, help="Optional clean text file (1 sentence/line).")
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_train_sample.jsonl"))
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.input_txt and args.input_txt.exists():
        seeds = [line.strip() for line in args.input_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        seeds = DEFAULT_CLEAN_SEEDS

    count = generate_synthetic_jsonl(seeds, args.output, num_samples=args.num_samples, seed=args.seed)
    print(f"Generated {count} synthetic Vietnamese Telex/Chat samples -> {args.output}")


if __name__ == "__main__":
    main()

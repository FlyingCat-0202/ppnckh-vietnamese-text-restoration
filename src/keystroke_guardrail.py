"""Surgical Per-Token Keystroke-Space Plausibility Guardrail & Reverse-IME English Recovery.

Inspired by and adapted from `LazyKeyboard` (RQ3 KeystrokePlausibilityGuard & P6 Reverse-IME),
extended with Active-IME Toneless-Word Over-Correction Protection:
1. Unambiguous Reverse-IME English Bijection (`mêting` -> `meeting`, `rêviư` -> `review`,
   `gôgle` -> `google`, `fêdback` -> `feedback`, `ưeb` -> `web`, `ưifi` -> `wifi`, `ưao` -> `wao`).
2. Strict Protected Span Locking (teencode, English code-switching, ALL-CAPS acronyms like `PR`/`UI`,
   CamelCase brands, numbers, and mid-sentence Capitalized Proper Nouns).
3. QWERTY-Weighted Damerau-Levenshtein Plausibility (`>= 0.48`) in Telex / VNI / ASCII space:
   surgically reverts semantic hallucinations on individual tokens without discarding valid fixes
   elsewhere in the same sentence.
4. Active-IME Toneless-Word Lock: When `>= 50%` of Vietnamese words in the input already carry
   diacritics (UniKey is ON), blocks the SLM from hallucinating 2+ extra modifier keys onto
   already-clean high-frequency toneless words (`cho` -> `chỗ`, `ngay` -> `ngày`).
"""

from __future__ import annotations

import difflib
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .english_lexicon import (
    SAFE_ENGLISH_WORDS,
    generate_ime_corruptions_for_english,
    is_english_word,
)
from .language_identifier import EN_CORE_FREQ, get_language_identifier
from .qwerty_noise import QWERTY_NEIGHBORS
from .teencode_lexicon import PRESERVED_TEENCODE_TOKENS, PROTECTED_CODE_SWITCH_WORDS
from .telex_engine import compose_telex, decompose_to_telex
from .vietnamese_phonology import (
    CHAR_TO_VOWEL_TONE,
    HIGH_FREQ_SYLLABLES,
    VOWEL_TONE_TABLE,
    is_valid_vietnamese_syllable,
    normalize_nfc,
    strip_all_diacritics,
)
from .word_splitter import LOANWORD_NO_SPLIT

_PUNCT_STRIP_RE = re.compile(r"^[^\wÀ-ỹà-ỹĐđ]+|[^\wÀ-ỹà-ỹĐđ]+$", re.UNICODE)
_URL_HANDLE_RE = re.compile(r"^(https?://|www\.|@|#)", re.IGNORECASE)
_NUMERIC_RE = re.compile(r"^\d+([.,:/-]\d+)*(k|m|b|h|p|s|%|đ|vnd|usd|gb|mb|ms)?$", re.IGNORECASE)

_EXTRA_ENGLISH_WORDS: Tuple[str, ...] = (
    "meeting", "feedback", "google", "review", "view", "folder", "order", "server",
    "cookie", "zoom", "tool", "book", "look", "room", "school", "cool", "screen",
    "keep", "sleep", "feel", "need", "week", "deep", "speed", "green", "free", "tree",
    "web", "website", "wifi", "window", "windows", "work", "word", "world", "wao", "wow",
    "start", "part", "smart", "chart", "card", "hard", "market", "target", "port", "sort",
    "short", "sport", "form", "import", "export", "report", "support", "error", "comment",
    "commit", "branch", "merge", "push", "pull", "clone", "script", "docker", "model",
    "train", "deploy", "debug", "update", "setup", "login", "logout", "online", "offline",
    "messenger", "telegram", "facebook", "youtube", "tiktok", "github", "gemini", "android",
)

ALL_ENGLISH_PROTECTED: Set[str] = (
    set(PROTECTED_CODE_SWITCH_WORDS) | set(LOANWORD_NO_SPLIT) | set(_EXTRA_ENGLISH_WORDS)
)

_QWERTY_ADJ: Set[Tuple[str, str]] = {
    (k1, k2)
    for k1, nbrs in QWERTY_NEIGHBORS.items()
    for k2, dist in nbrs
    if dist <= 1.55
}

_TONE_KEY_TO_ID = {"f": 1, "s": 2, "r": 3, "x": 4, "j": 5}


def strip_outer_punct(token: str) -> str:
    return _PUNCT_STRIP_RE.sub("", token)


def simulate_unikey_on_english(word: str) -> str:
    """Simulate typing an English ASCII word while Windows UniKey (Telex, standalone `w`->`ư`) is ON.

    Examples:
        `meeting` -> `mêting`, `feedback` -> `fêdback`, `google` -> `gôgle`,
        `review` -> `rêviư`, `web` -> `ưeb`, `wifi` -> `ưifi`, `wao` -> `ưao`, `folder` -> `fỏlde`.
    """
    buf: List[str] = []
    for ch in word.lower():
        if ch == "d" and buf and buf[-1] == "d":
            buf[-1] = "đ"
            continue
        if ch in ("a", "e", "o"):
            hat = {"a": "â", "e": "ê", "o": "ô"}[ch]
            # Match earlier plain vowel in buffer (adjacent first, else earlier in word)
            placed = False
            for idx in range(len(buf) - 1, -1, -1):
                base_tone = CHAR_TO_VOWEL_TONE.get(buf[idx])
                if base_tone and base_tone[0] == ch:
                    buf[idx] = VOWEL_TONE_TABLE[hat][base_tone[1]]
                    placed = True
                    break
            if not placed:
                buf.append(ch)
            continue
        if ch == "w":
            placed = False
            for idx in range(len(buf) - 1, -1, -1):
                base_tone = CHAR_TO_VOWEL_TONE.get(buf[idx])
                if base_tone and base_tone[0] in ("u", "o", "a"):
                    horn = {"u": "ư", "o": "ơ", "a": "ă"}[base_tone[0]]
                    buf[idx] = VOWEL_TONE_TABLE[horn][base_tone[1]]
                    placed = True
                    break
            if not placed:
                buf.append("ư")
            continue
        if ch in _TONE_KEY_TO_ID:
            tid = _TONE_KEY_TO_ID[ch]
            placed = False
            for idx in range(len(buf) - 1, -1, -1):
                base_tone = CHAR_TO_VOWEL_TONE.get(buf[idx])
                if base_tone and base_tone[1] == 0:
                    buf[idx] = VOWEL_TONE_TABLE[base_tone[0]][tid]
                    placed = True
                    break
            if not placed:
                buf.append(ch)
            continue
        buf.append(ch)
    return normalize_nfc("".join(buf))


def _build_reverse_ime_map() -> Dict[str, str]:
    rev_map: Dict[str, str] = {}
    for en_w in sorted(ALL_ENGLISH_PROTECTED | SAFE_ENGLISH_WORDS):
        if not en_w.isalpha() or len(en_w) < 3:
            continue
        for corr in generate_ime_corruptions_for_english(en_w):
            if corr != en_w and not corr.isascii() and not is_valid_vietnamese_syllable(corr):
                # Prefer shorter/more common base word if two rare forms collide
                rev_map.setdefault(corr.lower(), en_w)
    return rev_map


UNAMBIGUOUS_REVERSE_IME_MAP: Dict[str, str] = _build_reverse_ime_map()


def compose_vni_token(token: str) -> str:
    """Convert VNI digit-keystroke token (`d9i` -> `đi`, `ho5c` -> `học`, `tie61ng` -> `tiếng`) via Telex bridge."""
    if not any(ch.isdigit() for ch in token) or not any(ch.isalpha() for ch in token):
        return token
    # Skip pure numbers with units like '100k', '3d', '24h', '50mb'
    if _NUMERIC_RE.match(token):
        return token
    out: List[str] = []
    for ch in token:
        if ch == "1":
            out.append("s")
        elif ch == "2":
            out.append("f")
        elif ch == "3":
            out.append("r")
        elif ch == "4":
            out.append("x")
        elif ch == "5":
            out.append("j")
        elif ch == "6":
            # Duplicate last a/e/o in buffer to trigger circumflex in compose_telex
            for idx in range(len(out) - 1, -1, -1):
                if out[idx].lower() in ("a", "e", "o"):
                    out.append(out[idx].lower())
                    break
            else:
                return token
        elif ch in ("7", "8"):
            out.append("w")
        elif ch == "9":
            out.append("d")
        else:
            out.append(ch)
    cand = compose_telex("".join(out).lower())
    return cand if is_valid_vietnamese_syllable(cand) else token


def qwerty_damerau_similarity(a: str, b: str) -> float:
    """Normalized [0.0, 1.0] Damerau-Levenshtein similarity with QWERTY neighbor cost 0.45 and swap cost 0.50."""
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0

    dp = [[0.0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = float(i)
    for j in range(lb + 1):
        dp[0][j] = float(j)

    for i in range(1, la + 1):
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cb = b[j - 1]
            if ca == cb:
                sub_cost = 0.0
            elif (ca, cb) in _QWERTY_ADJ:
                sub_cost = 0.45
            else:
                sub_cost = 1.0

            best = min(
                dp[i - 1][j] + 1.0,
                dp[i][j - 1] + 1.0,
                dp[i - 1][j - 1] + sub_cost,
            )
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                best = min(best, dp[i - 2][j - 2] + 0.50)
            dp[i][j] = best

    return max(0.0, 1.0 - (dp[la][lb] / float(max(la, lb))))


def is_strict_protected_token(
    token: str,
    token_index: int = 0,
    extra_protected: Optional[Set[str]] = None,
) -> bool:
    """Return True if `token` must NEVER be altered by the neural SLM."""
    if _URL_HANDLE_RE.match(token):
        return True
    clean = normalize_nfc(strip_outer_punct(token))
    if not clean:
        return True
    if _NUMERIC_RE.match(clean):
        return True

    low = clean.lower()
    if low in PRESERVED_TEENCODE_TOKENS or low in ALL_ENGLISH_PROTECTED or is_english_word(low):
        return True
    if extra_protected and low in extra_protected:
        return True

    # ALL-CAPS acronyms (PR, UI, API, GPU, NCKH)
    if len(clean) >= 2 and clean.isupper() and any(c.isalpha() for c in clean):
        return True
    # CamelCase / PascalCase brands (GitHub, YouTube, PyTorch)
    if len(clean) >= 2 and clean.isalpha() and any(c.isupper() for c in clean[1:]):
        return True
    # Mid-sentence Capitalized Proper Nouns (Hoàng, Vân, Tú, Đà, Nẵng)
    if token_index > 0 and len(clean) >= 2 and clean[0].isupper() and clean.isalpha():
        return True
    return False


def token_edit_plausibility(src_tok: str, pred_tok: str) -> float:
    """Return [0.0, 1.0] keystroke plausibility that `pred_tok` is a genuine typo-fix of `src_tok`."""
    s_clean = normalize_nfc(strip_outer_punct(src_tok)).lower()
    p_clean = normalize_nfc(strip_outer_punct(pred_tok)).lower()
    if not s_clean or not p_clean:
        return 1.0 if s_clean == p_clean else 0.0
    if s_clean == p_clean:
        return 1.0

    s_asc = strip_all_diacritics(s_clean)
    p_asc = strip_all_diacritics(p_clean)
    if s_asc == p_asc:
        return 1.0

    # Reverse-IME English match ('mêting' -> 'meeting', 'rêviư' -> 'review')
    rev_sim = 0.0
    if p_clean.isascii() and p_clean.isalpha():
        corr_u = simulate_unikey_on_english(p_clean)
        if corr_u == s_clean:
            return 1.0
        rev_sim = qwerty_damerau_similarity(s_clean, corr_u)

    s_tx = (decompose_to_telex(s_clean) or [s_clean])[0]
    p_tx_list = decompose_to_telex(p_clean) or [p_clean]
    sim_tx = max(qwerty_damerau_similarity(s_tx, p_tx) for p_tx in p_tx_list[:2])
    sim_asc = qwerty_damerau_similarity(s_asc, p_asc)

    return max(sim_asc, sim_tx, rev_sim)


def sentence_accent_ratio(words: Sequence[str]) -> float:
    """Fraction of multi-letter non-protected Vietnamese words that already carry diacritics."""
    vn_candidates = 0
    accented = 0
    for idx, w in enumerate(words):
        clean = normalize_nfc(strip_outer_punct(w))
        low = clean.lower()
        if len(low) < 2 or not clean.isalpha():
            continue
        if is_strict_protected_token(w, token_index=idx):
            continue
        vn_candidates += 1
        if not low.isascii():
            accented += 1
    return (accented / vn_candidates) if vn_candidates >= 3 else 0.0


def _is_valid_output_token(pred_tok: str) -> bool:
    """Ensure SLM-modified output token is a valid Vietnamese syllable, teencode, or English word (blocks 'đôé', 'thằngng')."""
    clean = normalize_nfc(strip_outer_punct(pred_tok))
    if not clean or _NUMERIC_RE.match(clean):
        return True
    low = clean.lower()
    if low in PRESERVED_TEENCODE_TOKENS or low in ALL_ENGLISH_PROTECTED or low in EN_CORE_FREQ or is_english_word(low):
        return True
    if clean.isupper() and len(clean) >= 2:
        return True
    return is_valid_vietnamese_syllable(low)


def apply_surgical_keystroke_guardrail(
    raw_input: str,
    pre_slm_text: str,
    slm_pred: str,
    extra_protected: Optional[Set[str]] = None,
    en_mask: Optional[Sequence[bool]] = None,
    min_plausibility: float = 0.48,
) -> Tuple[str, List[str]]:
    """Verify each SLM-predicted word in keystroke space, lock EN islands & reject invalid syllables."""
    pre_toks = pre_slm_text.strip().split()
    pred_toks = slm_pred.strip().split()
    raw_toks = raw_input.strip().split()
    notes: List[str] = []

    if not pre_toks or not pred_toks:
        return slm_pred, notes

    if en_mask is None:
        en_mask = [tg == "EN" for tg in get_language_identifier().tag_tokens(pre_toks)]

    def _locked(i: int) -> bool:
        if en_mask and i < len(en_mask) and en_mask[i]:
            return True
        return is_strict_protected_token(pre_toks[i], token_index=i, extra_protected=extra_protected)

    # Severe length hallucination guard
    if abs(len(pred_toks) - len(pre_toks)) > max(3, int(0.35 * len(pre_toks))):
        notes.append("Guardrail: chặn lệch cấu trúc câu từ SLM")
        return pre_slm_text, notes

    if len(pre_toks) != len(pred_toks):
        pre_keys = [strip_all_diacritics(strip_outer_punct(t).lower()) for t in pre_toks]
        pred_keys = [strip_all_diacritics(strip_outer_punct(t).lower()) for t in pred_toks]
        matcher = difflib.SequenceMatcher(a=pre_keys, b=pred_keys)
        repaired_var: List[str] = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for k, p_tok in zip(range(i1, i2), pred_toks[j1:j2]):
                    if _locked(k) or not _is_valid_output_token(p_tok):
                        repaired_var.append(pre_toks[k])
                    else:
                        repaired_var.append(p_tok)
            elif tag in ("replace", "delete"):
                if all(_locked(k) for k in range(i1, i2)) or not all(
                    _is_valid_output_token(pt) for pt in pred_toks[j1:j2]
                ):
                    notes.append(f"Guardrail (Protected/Orthography): giữ nguyên '{' '.join(pre_toks[i1:i2])}'")
                    repaired_var.extend(pre_toks[i1:i2])
                else:
                    repaired_var.extend(pred_toks[j1:j2])
            elif tag == "insert":
                repaired_var.extend(pt for pt in pred_toks[j1:j2] if _is_valid_output_token(pt))
        return " ".join(repaired_var), notes

    active_ime = sentence_accent_ratio(raw_toks) >= 0.50
    out: List[str] = []

    for idx, (s_tok, p_tok) in enumerate(zip(pre_toks, pred_toks)):
        if s_tok == p_tok:
            out.append(p_tok)
            continue

        # 1. Protected token OR Viterbi-HMM English island lock ('how', 'does', 'PR', 'delete', ...)
        if _locked(idx):
            out.append(s_tok)
            continue

        # 1b. Strict Output Syllable Orthography Check (blocks 'đôé', 'thằngng', 'nananh')
        if not _is_valid_output_token(p_tok):
            notes.append(f"Guardrail (Orthography): chặn âm tiết lỗi '{p_tok}', giữ '{s_tok}'")
            out.append(s_tok)
            continue

        # 2. Active-IME Toneless-Word Lock:
        # When >= 50% of the sentence is accented (UniKey is ON) and the user originally typed a clean,
        # high-frequency toneless word ('cho', 'ngay', 'xem', 'theo', 'trong', 'hay'), block the SLM from
        # inventing 2+ extra Telex modifiers (e.g. 'cho' -> 'chỗ' requires '+o' and '+x'!).
        s_clean = normalize_nfc(strip_outer_punct(s_tok)).lower()
        p_clean = normalize_nfc(strip_outer_punct(p_tok)).lower()
        orig_was_ascii = (
            len(raw_toks) == len(pre_toks)
            and strip_outer_punct(raw_toks[idx]).lower() == s_clean
            and s_clean.isascii()
        )
        if active_ime and orig_was_ascii and HIGH_FREQ_SYLLABLES.get(s_clean, 0.0) >= 9.0:
            p_tx = (decompose_to_telex(p_clean) or [p_clean])[0]
            extra_keys = len(p_tx) - len(s_clean)
            if extra_keys >= 2:
                notes.append(f"Guardrail (Active-IME): giữ nguyên '{s_tok}' (chặn sửa lố '{p_tok}')")
                out.append(s_tok)
                continue

        # 3. Keystroke-space plausibility check (blocks semantic hallucinations like 'dduocjw' -> 'chuyển')
        if token_edit_plausibility(s_tok, p_tok) >= min_plausibility:
            out.append(p_tok)
        else:
            notes.append(f"Guardrail (Keystroke): chặn ảo giác '{s_tok}' -> '{p_tok}'")
            out.append(s_tok)

    return " ".join(out), notes

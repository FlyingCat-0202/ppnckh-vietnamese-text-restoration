"""Phonology-, Telex-, and Teencode-Aware Vietnamese Run-On Word Splitter ('Tách từ dính chữ').

Solves fast-typing missing-space errors BEFORE passing text into the SLM (Sailor2 / ViSoBERT):
    - 'nhuv'           -> 'nhu v'          (syllable + 1-char teencode clitic)
    - 'truioi'         -> 'troi oi'        (merged exclamation + QWERTY u<->o vowel slip -> 'trời ơi')
    - 'mafchuwri'      -> 'maf chuwri'     (merged raw Telex syllables -> 'mà chửi')
    - 'tieengsvieetj'  -> 'tieengs vieetj' (merged raw Telex -> 'tiếng việt')
    - 'saoko'          -> 'sao ko'         (syllable + teencode)
    - 'muondoxe'       -> 'muon do xe'     (3 merged unaccented syllables -> 'muốn đỗ xe')
    - 'khongbiet'      -> 'khong biet'     (merged compound -> 'không biết')

Safety-First Anti-Over-Splitting Guarantees:
    NEVER splits:
    1. Single valid accented or ASCII Vietnamese syllables ('nguoi', 'muon', 'buon', 'truong', 'nghieng').
    2. Single valid raw Telex syllables ('chuwri'->'chửi', 'nghix'->'nghĩ', 'dduowcj'->'được').
    3. Single 1-keystroke Telex typos ('bod'->'bò', 'dduowck'->'được', 'hcoj'->'học', 'phor'->'phở').
    4. English / loanwords / tech terms ('camera', 'video', 'laptop', 'messenger', 'telegram', 'review').
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from .english_lexicon import is_english_word
from .qwerty_noise import weighted_telex_distance
from .teencode_lexicon import PRESERVED_TEENCODE_TOKENS, PROTECTED_CODE_SWITCH_WORDS
from .telex_engine import compose_telex, decompose_to_telex
from .vietnamese_phonology import (
    build_syllable_lexicon,
    is_valid_vietnamese_syllable,
    normalize_nfc,
    strip_all_diacritics,
)

# Extra English / international loanwords commonly typed in Vietnamese chat that happen
# to look decomposable into ASCII Vietnamese syllables (e.g. 'ca'+'me'+'ra', 'vi'+'deo')
LOANWORD_NO_SPLIT: Set[str] = {
    "camera", "video", "videos", "audio", "radio", "studio", "media", "alo", "hallo",
    "laptop", "desktop", "tablet", "iphone", "ipad", "android", "samsung", "xiaomi",
    "oppo", "vivo", "nokia", "sony", "asus", "acer", "dell", "lenovo", "macbook",
    "google", "chrome", "safari", "firefox", "youtube", "tiktok", "facebook", "insta",
    "instagram", "messenger", "telegram", "whatsapp", "discord", "zalo", "viber", "skype",
    "shopee", "lazada", "tiki", "grab", "uber", "momo", "zalopay", "vnpay", "viettel",
    "vinaphone", "mobifone", "fpt", "vietcombank", "techcombank", "mb", "acb", "bidv",
    "karaoke", "cafe", "coffee", "pizza", "burger", "sushi", "ramen", "menu", "buffet",
    "hotel", "resort", "villa", "cinema", "drama", "anime", "manga", "game", "gamer",
    "idol", "fan", "anti", "avatar", "profile", "status", "story", "stories", "reel",
    "online", "offline", "livestream", "podcast", "blog", "vlog", "wifi", "internet",
    "data", "database", "server", "client", "router", "modem", "cable", "bluetooth",
    "python", "java", "javascript", "typescript", "golang", "rust", "kotlin", "swift",
    "kaggle", "colab", "jupyter", "notebook", "github", "gitlab", "docker", "linux",
    "windows", "macos", "ubuntu", "tensor", "pytorch", "onnx", "gguf", "llama", "qwen",
    "sailor", "bamibert", "phobert", "visobert", "bartpho", "vit5", "transformer",
    "token", "tokens", "prompt", "prompts", "layer", "layers", "epoch", "epochs",
    "batch", "adam", "adamw", "lora", "qlora", "adapter", "adapters", "checkpoint",
    "aha", "huhu", "haha", "hihi", "hehe", "hoho", "kaka", "wao", "wow", "oke", "okela",
}

# Utterance-final or post-word 1-char Vietnamese chat clitics allowed ONLY as the LAST piece
# (or first piece for pronouns 't', 'm') when splitting run-on words like 'nhuv', 'saov', 'xongr', 'gìj'
FINAL_CHAT_CLITICS: Dict[str, float] = {
    "v": 8.9,   # vậy ('như v', 'sao v', 'làm gì v')
    "z": 8.6,   # vậy ('sao z', 'gì z')
    "r": 8.5,   # rồi ('xong r', 'về r', 'ăn r')
    "j": 8.5,   # gì  ('làm j', 'ăn j', 'cái j')
    "k": 8.6,   # không ('ăn k', 'đi k', 'được k')
    "m": 8.5,   # mày ('sao m', 'chưa m', 'đâu m')
    "t": 8.4,   # tao/tôi ('chửi t', 'cho t', 'của t')
}

INITIAL_PRONOUN_CLITICS: Dict[str, float] = {
    "t": 8.5,   # 'tko' -> 't ko', 'tđi' -> 't đi'
    "m": 8.5,   # 'mko' -> 'm ko'
}

# Multi-character teencode tokens that frequently stick to neighboring syllables without space
MULTI_CHAR_TEENCODE_SCORES: Dict[str, float] = {
    "ko": 9.8, "dc": 9.6, "đc": 9.6, "bt": 9.3, "vs": 9.4, "cx": 9.3, "chx": 9.1,
    "mk": 9.3, "mik": 9.2, "mn": 9.4, "mng": 9.1, "ntn": 9.3, "hnay": 9.3, "hqua": 9.1,
    "bjo": 9.0, "hok": 9.1, "khum": 9.0, "wa": 9.0, "zui": 9.0, "lun": 9.0, "nhìu": 9.0,
    "trc": 8.9, "trg": 8.8, "lm": 8.9, "nhg": 8.8, "kbt": 9.1, "bth": 9.0, "nx": 9.0,
}

# High-confidence colloquial run-on / vowel-slip normalizations before SLM
COLLOQUIAL_RUNON_OVERRIDES: Dict[str, str] = {
    "truioi": "troi oi",
    "trùioi": "trùi ơi",
    "troioi": "troi oi",
    "trờiơi": "trời ơi",
    "trùiui": "trùi ui",
    "truiui": "trùi ui",
    "oimeoi": "ôi mẹ ơi",
    "oitroioi": "ôi trời ơi",
    "trờiiơii": "trời ơi",
}

# Common unaccented bigram boosts to reward natural multi-word splits over accidental splits
SPLIT_BIGRAM_BONUS: Dict[Tuple[str, str], float] = {
    ("nhu", "v"): 2.8, ("như", "v"): 2.8, ("sao", "v"): 2.6, ("gi", "v"): 2.6, ("gì", "v"): 2.6,
    ("sao", "z"): 2.5, ("sao", "ko"): 2.8, ("sao", "k"): 2.4, ("xong", "r"): 2.6,
    ("ve", "r"): 2.2, ("về", "r"): 2.6, ("an", "r"): 2.0, ("ăn", "r"): 2.5,
    ("hom", "nay"): 3.0, ("hom", "qua"): 2.8, ("ngay", "mai"): 2.8, ("toi", "nay"): 2.8,
    ("khong", "biet"): 3.0, ("ko", "biet"): 3.0, ("ko", "bt"): 2.8, ("chua", "biet"): 2.6,
    ("muon", "do"): 2.2, ("do", "xe"): 2.6, ("di", "an"): 2.5, ("an", "com"): 2.6,
    ("an", "pho"): 2.6, ("di", "hoc"): 2.6, ("di", "ngu"): 2.6, ("di", "lam"): 2.6,
    ("cam", "on"): 2.8, ("xin", "loi"): 2.8, ("moi", "nguoi"): 3.0, ("nhu", "the"): 2.6,
    ("the", "nao"): 2.8, ("troi", "oi"): 3.2, ("trui", "oi"): 3.0, ("quynh", "t"): 2.4,
    ("chui", "t"): 2.4, ("cho", "t"): 2.2, ("cua", "t"): 2.2, ("hoi", "tu"): 2.0,
}


class VietnameseWordSplitter:
    """Fast Viterbi Run-On Token Splitter grounded in Vietnamese phonology & Telex."""

    def __init__(self, lexicon: Optional[Dict[str, float]] = None) -> None:
        self.lexicon = lexicon or build_syllable_lexicon()
        # Map ASCII-stripped syllable -> max unigram frequency among its accented realizations
        self.ascii_max_freq: Dict[str, float] = {}
        # Set of canonical Telex forms of high/medium-frequency syllables (for single-typo guard)
        self.telex_to_freq: Dict[str, float] = {}
        self.telex_by_len: Dict[int, List[Tuple[str, float]]] = {}

        for syl, freq in self.lexicon.items():
            ascii_s = strip_all_diacritics(syl)
            if freq > self.ascii_max_freq.get(ascii_s, 0.0):
                self.ascii_max_freq[ascii_s] = freq
            if freq >= 7.8:
                for tx in decompose_to_telex(syl)[:2]:
                    if freq > self.telex_to_freq.get(tx, 0.0):
                        self.telex_to_freq[tx] = freq

        for tx, freq in self.telex_to_freq.items():
            self.telex_by_len.setdefault(len(tx), []).append((tx, freq))

    def _is_single_telex_typo(self, low: str) -> bool:
        """Return True if `low` is a tight 1-keystroke Telex slip of a single common syllable (e.g. 'bod', 'dduowck', 'phor', 'hcoj')."""
        if not low.isascii() or len(low) > 8:
            return False
        # Crucial exception: if `low` ends with a non-Telex chat clitic ('v', 'z', 'k') and prefix is a very common word
        # (like 'nhuv' = 'nhu' + 'v', 'saov' = 'sao' + 'v', 'saoko' = 'sao' + 'ko'), do NOT lock it as a single typo!
        if len(low) >= 3 and low[-1] in ("v", "z", "k") and self.ascii_max_freq.get(low[:-1], 0.0) >= 8.8:
            return False

        for cand_len in (len(low) - 1, len(low), len(low) + 1):
            for tx, _freq in self.telex_by_len.get(cand_len, ()):
                if abs(len(tx) - len(low)) <= 1 and tx[0] == low[0]:
                    if weighted_telex_distance(low, tx) <= 0.85:
                        return True
        return False

    def is_protected_single_unit(self, token: str) -> bool:
        """Strictly protect valid single syllables, valid single Telex words, teencode, and English."""
        low = normalize_nfc(token.lower())
        if len(low) <= 2:
            return True
        if not all(ch.isalpha() for ch in low):
            return True
        if (
            low in PROTECTED_CODE_SWITCH_WORDS
            or low in PRESERVED_TEENCODE_TOKENS
            or low in LOANWORD_NO_SPLIT
            or is_english_word(low)
        ):
            return True
        # 1. Valid Vietnamese syllable (accented or bare)
        if is_valid_vietnamese_syllable(low):
            return True
        # 2. Matches ASCII-stripped form of ANY single valid Vietnamese syllable (protects 'nguoi', 'muon', 'truong'!)
        if low in self.ascii_max_freq:
            return True
        # 3. Raw Telex that composes directly into ONE valid Vietnamese syllable (protects 'chuwri', 'nghix', 'maf', 'tieengs')
        if low.isascii():
            composed = compose_telex(low)
            if composed != low and is_valid_vietnamese_syllable(composed):
                return True
        # 4. Tight 1-keystroke Telex slip of a single common syllable (protects 'bod', 'dduowck', 'hcoj', 'phor')
        if self._is_single_telex_typo(low):
            return True
        return False

    def _piece_score(self, piece: str, is_first: bool, is_last: bool) -> Optional[float]:
        """Return log-plausibility score in [4.0, 10.0] if `piece` is a valid word/syllable/clitic, else None."""
        if not piece:
            return None

        # Single-character pieces are ONLY valid if they are recognized Vietnamese chat clitics at boundaries
        # (or 'o'/'y'/'a'/'u' accented like 'ở', 'ý', 'ạ', 'ừ')
        if len(piece) == 1:
            if not piece.isascii() and is_valid_vietnamese_syllable(piece):
                return self.lexicon.get(piece, 8.2)
            if is_last and piece in FINAL_CHAT_CLITICS:
                return FINAL_CHAT_CLITICS[piece]
            if is_first and piece in INITIAL_PRONOUN_CLITICS:
                return INITIAL_PRONOUN_CLITICS[piece]
            return None

        # Multi-character teencode ('ko', 'dc', 'vs', 'mn', 'bt', ...)
        if piece in MULTI_CHAR_TEENCODE_SCORES:
            return MULTI_CHAR_TEENCODE_SCORES[piece]

        # Accented valid Vietnamese syllable (e.g. 'ngủ' in 'ngủchưa', 'mà' in 'màchửi')
        if not piece.isascii():
            if is_valid_vietnamese_syllable(piece):
                return self.lexicon.get(piece, 7.5)
            return None

        # ASCII unaccented Vietnamese syllable (e.g. 'nhu', 'hom', 'nay', 'muon', 'do', 'xe', 'trui', 'oi')
        if piece in self.ascii_max_freq:
            return self.ascii_max_freq[piece]

        # Raw Telex syllable inside a merged word (e.g. 'maf' + 'chuwri' -> 'maf chuwri', 'tieengs' + 'vieetj')
        composed = compose_telex(piece)
        if composed != piece and is_valid_vietnamese_syllable(composed):
            return self.lexicon.get(composed, 7.8)

        return None

    def split_token(
        self,
        token: str,
        user_split_overrides: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        """Split a run-on merged token into separate tokens if confident, else return `[token]`."""
        clean = normalize_nfc(token.strip())
        if not clean:
            return []
        low = clean.lower()

        # Priority 0: Explicit user-taught split overrides (from UserStyleMemory!)
        if user_split_overrides and low in user_split_overrides:
            return user_split_overrides[low].split()

        # Priority 1: Known colloquial run-on exclamations (e.g. 'truioi' -> ['troi', 'oi'])
        if low in COLLOQUIAL_RUNON_OVERRIDES:
            return COLLOQUIAL_RUNON_OVERRIDES[low].split()

        # Priority 2: Strictly protect valid single units
        if self.is_protected_single_unit(clean):
            return [clean]

        # Priority 3: Viterbi DP segmentation into k >= 2 valid Vietnamese / Telex / Teencode pieces
        n = len(low)
        if n < 3 or n > 28:
            return [clean]

        # dp[i] = (best_total_score, list_of_pieces_up_to_i)
        dp: List[Optional[Tuple[float, List[str]]]] = [None] * (n + 1)
        dp[0] = (0.0, [])

        for i in range(n):
            if dp[i] is None:
                continue
            prev_score, prev_pieces = dp[i]
            # Max single piece length is 9 (e.g. 'nghiengs')
            for j in range(i + 1, min(n, i + 9) + 1):
                # Do not allow taking the entire unsplit string (0 -> n)
                if i == 0 and j == n:
                    continue
                piece = low[i:j]
                p_score = self._piece_score(piece, is_first=(i == 0), is_last=(j == n))
                if p_score is None:
                    continue

                # Weight score by character length of the piece + boundary penalty (-4.5)
                # so full syllables ('muon'=4 chars, 'hom'+'nay'=3+3) strictly beat tiny shards ('mu'+'on', 'ho'+'mn'+'ay')!
                step_score = (len(piece) * p_score) - (4.5 if i > 0 else 0.0)
                if prev_pieces:
                    bg_bonus = SPLIT_BIGRAM_BONUS.get((prev_pieces[-1], piece), 0.0) * 1.5
                    step_score += bg_bonus

                cand_total = prev_score + step_score
                if dp[j] is None or cand_total > dp[j][0]:
                    dp[j] = (cand_total, prev_pieces + [piece])

        best = dp[n]
        if best is None or len(best[1]) < 2:
            return [clean]

        pieces = best[1]
        # Require strong average piece plausibility (>= 7.8) to avoid chopping unknown foreign words
        raw_piece_scores = [
            self._piece_score(p, is_first=(idx == 0), is_last=(idx == len(pieces) - 1)) or 0.0
            for idx, p in enumerate(pieces)
        ]
        avg_quality = sum(raw_piece_scores) / len(pieces)
        has_bigram_support = any(
            (pieces[k], pieces[k + 1]) in SPLIT_BIGRAM_BONUS for k in range(len(pieces) - 1)
        )
        if avg_quality < 7.8 and not has_bigram_support:
            return [clean]

        # Anti-Foreign/English CV+CV Chopping Guard:
        # Reject pure-ASCII splits consisting exclusively of short <=2-char open CV shards
        # (`de+le+te` from `delete`, `re+mo+te` from `remote`, `ho+me` from `home`, `ka+ra+te` from `karate`)
        # when there is NO bigram support, NO chat clitic, NO teencode, and NO Telex composition.
        if (
            low.isascii()
            and not has_bigram_support
            and all(
                len(p) <= 2
                and p not in FINAL_CHAT_CLITICS
                and p not in INITIAL_PRONOUN_CLITICS
                and p not in MULTI_CHAR_TEENCODE_SCORES
                and compose_telex(p) == p
                for p in pieces
            )
        ):
            return [clean]

        # Normalize colloquial 'trui oi' -> 'troi oi' so downstream SLM restores 'trời ơi' reliably
        for k in range(len(pieces) - 1):
            if pieces[k] == "trui" and pieces[k + 1] == "oi":
                pieces[k] = "troi"

        # Preserve initial capitalization if original started with uppercase
        if clean[0].isupper() and pieces[0]:
            pieces[0] = pieces[0][0].upper() + pieces[0][1:]

        return pieces

    def split_sentence(
        self,
        text: str,
        user_split_overrides: Optional[Dict[str, str]] = None,
    ) -> Tuple[str, List[Tuple[str, str]]]:
        """Pre-split any run-on tokens in `text`, preserving original whitespace/punctuation.

        Returns `(pre_split_text, list_of_(original_token, split_str))`.
        """
        import re
        from .language_identifier import get_language_identifier

        norm_t = normalize_nfc(text)
        lid = get_language_identifier()
        if lid.is_predominantly_english(norm_t):
            return norm_t, []

        token_re = re.compile(r"([A-Za-zÀ-ỹà-ỹĐđ0-9_@#/:\.-]+)|(\s+|[^\w\s])", re.UNICODE)
        parts: List[Tuple[bool, str]] = []
        for m in token_re.finditer(norm_t):
            word_part, sep_part = m.group(1), m.group(2)
            if word_part is not None:
                parts.append((True, word_part))
            elif sep_part is not None:
                parts.append((False, sep_part))

        w_indices = [i for i, (is_w, _) in enumerate(parts) if is_w]
        en_tags = lid.tag_tokens([parts[i][1] for i in w_indices])
        en_idx_set = {w_indices[pos] for pos, tg in enumerate(en_tags) if tg == "EN"}

        out_parts: List[str] = []
        splits_applied: List[Tuple[str, str]] = []
        for idx, (is_w, chunk) in enumerate(parts):
            if not is_w or idx in en_idx_set:
                out_parts.append(chunk)
                continue
            pieces = self.split_token(chunk, user_split_overrides=user_split_overrides)
            joined = " ".join(pieces)
            if len(pieces) > 1:
                splits_applied.append((chunk, joined))
            out_parts.append(joined)

        return "".join(out_parts), splits_applied

"""Deterministic Pre-SLM Telex, Transposition & Truncated-Syllable Preprocessor.

Handles THREE major structural keystroke phenomena BEFORE feeding text to a BPE SLM (Sailor2 / Qwen):
1. Deferred & Non-Standard Telex Orders:
   `daaud` -> `đâu`, `casi` -> `cái`, `ngihx` -> `nghĩ`, `thsuw` -> `thứ`.
2. Plain Transpositions Colliding with Foreign Subwords:
   `trio` -> `troi` (so SLM restores `"có hiểu hk v trời"` instead of keeping English `"trio"`).
3. Missing-Character / Truncated Vietnamese Syllables ('Gõ thiếu chữ'):
   In Vietnamese phonology, bound nuclei (`iê, yê, uô, ươ, ă, â`) and incomplete codas (`-g`, `-c`)
   CANNOT form valid open syllables! When a user drops a letter while typing:
     - `liệ` / `lieej`   -> `liệu` (or `liệt` in context `"tê liệ"`)
     - `đượ` / `dduowj`  -> `được`
     - `ngườ` / `nguowf` -> `người`
     - `muố` / `muoos`   -> `muốn` (or `muối` in context `"cơm muố"`)
     - `trườ` / `trươn`  -> `trường`
     - `chuyệ` / `tuyệ`  -> `chuyện` / `tuyệt`
     - `việ` / `vieej`   -> `việc` / `việt` / `viện` (disambiguated by neighbor context!)
     - `nhưg` / `thíc`   -> `nhưng` / `thích`
   Because these truncated tokens already carry composed diacritics (`ệ, ợ, ờ, ố`), a neural SLM
   trained not to over-correct accented text will mistakenly leave `liệ`, `đượ`, `muố` broken unless
   this phonological completion layer restores them first!
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .english_lexicon import is_english_word
from .keystroke_guardrail import UNAMBIGUOUS_REVERSE_IME_MAP, compose_vni_token
from .language_identifier import BilingualLanguageIdentifier
from .teencode_lexicon import PRESERVED_TEENCODE_TOKENS, PROTECTED_CODE_SWITCH_WORDS
from .telex_engine import compose_telex
from .vietnamese_phonology import (
    CHAR_TO_VOWEL_TONE,
    HIGH_FREQ_SYLLABLES,
    VOWEL_TONE_TABLE,
    apply_tone_to_rhyme,
    build_syllable_lexicon,
    is_valid_vietnamese_syllable,
    normalize_nfc,
    parse_syllable,
    strip_all_diacritics,
    strip_tone_only,
)
from .word_splitter import LOANWORD_NO_SPLIT

EXTRA_SLANG_KEEP: Set[str] = {
    "lmao", "lol", "rofl", "omg", "wtf", "idk", "ikr", "btw", "brb", "afk", "gg", "ez", "wp",
    "npc", "mvp", "vip", "pro", "bro", "sis", "boss", "team", "club", "clb", "nckh", "cntt",
}

# Contextual collocation table (ASCII-stripped neighbor -> accented candidate boost)
# Used ONLY when a truncated syllable has multiple valid completions (e.g. 'liệ' -> 'liệu' vs 'liệt',
# 'việ' -> 'việc' vs 'việt' vs 'viện', 'muố' -> 'muốn' vs 'muối', 'tiế' -> 'tiếng' vs 'tiếp' vs 'tiết')
TRUNCATED_CONTEXT_LEFT: Dict[Tuple[str, str], float] = {
    ("tai", "liệu"): 3.5, ("du", "liệu"): 3.5, ("nguyen", "liệu"): 3.5, ("vat", "liệu"): 3.5,
    ("hoc", "liệu"): 3.5, ("so", "liệu"): 3.5, ("tu", "liệu"): 3.5, ("nhien", "liệu"): 3.5,
    ("te", "liệt"): 4.0, ("bai", "liệt"): 4.0, ("ac", "liệt"): 3.8, ("quyet", "liệt"): 3.8,
    ("tieng", "việt"): 4.2, ("nguoi", "việt"): 4.0, ("nuoc", "việt"): 3.8,
    ("benh", "viện"): 4.2, ("thu", "viện"): 4.0, ("hoc", "viện"): 3.8, ("nhap", "viện"): 4.0,
    ("cong", "việc"): 4.2, ("lam", "việc"): 4.2, ("tim", "việc"): 3.8, ("moi", "việc"): 3.8,
    ("com", "muối"): 3.8, ("dua", "muối"): 3.8, ("ca", "muối"): 3.6, ("hat", "muối"): 3.8,
    ("mam", "muối"): 3.8, ("chao", "muối"): 3.5,
    ("noi", "tiếng"): 3.8, ("mot", "tiếng"): 3.5, ("hai", "tiếng"): 3.5, ("may", "tiếng"): 3.5,
    ("thoi", "tiết"): 4.0, ("chi", "tiết"): 4.0,
    ("truc", "tiếp"): 4.0, ("gian", "tiếp"): 4.0, ("ke", "tiếp"): 3.8, ("lien", "tiếp"): 3.8,
    ("nguy", "hiểm"): 4.0, ("bao", "hiểm"): 4.0, ("mao", "hiểm"): 3.8,
    ("bieu", "hiển"): 3.2,
    ("uong", "nước"): 3.8, ("chai", "nước"): 3.6, ("ly", "nước"): 3.6, ("dat", "nước"): 3.8,
    ("thit", "nướng"): 4.0, ("do", "nướng"): 4.0, ("lau", "nướng"): 4.0, ("ga", "nướng"): 4.0,
    ("len", "trường"): 3.8, ("den", "trường"): 3.8, ("o", "trường"): 3.6, ("nha", "trường"): 3.8,
    ("doi", "trưởng"): 3.8, ("lop", "trưởng"): 3.8, ("nhom", "trưởng"): 3.8,
}

TRUNCATED_CONTEXT_RIGHT: Dict[Tuple[str, str], float] = {
    ("liệu", "co"): 3.2, ("liệu", "ma"): 3.2, ("liệu", "rằng"): 3.5, ("liệu", "rang"): 3.5,
    ("liệu", "hon"): 2.8, ("liệu", "chừng"): 3.2,
    ("liệt", "ke"): 4.2, ("liệt", "kê"): 4.2, ("liệt", "si"): 4.0, ("liệt", "sĩ"): 4.0,
    ("việt", "nam"): 4.5,
    ("việc", "nay"): 3.5, ("việc", "do"): 3.2, ("việc", "gi"): 3.5, ("việc", "nha"): 3.2,
    ("muốn", "di"): 3.2, ("muốn", "an"): 3.2, ("muốn", "lam"): 3.2, ("muốn", "ngu"): 3.2,
    ("muốn", "do"): 3.2, ("muốn", "hoi"): 3.0, ("muốn", "noi"): 3.0,
    ("muối", "ot"): 4.0, ("muối", "tieu"): 4.0, ("muối", "chấm"): 3.8,
    ("tiếng", "anh"): 4.0, ("tiếng", "viet"): 4.2, ("tiếng", "việt"): 4.2, ("tiếng", "trung"): 3.8,
    ("tiếp", "tuc"): 4.2, ("tiếp", "theo"): 4.2, ("tiếp", "nhan"): 3.8,
    ("hiểu", "ko"): 3.5, ("hiểu", "hk"): 3.5, ("hiểu", "chua"): 3.5, ("hiểu", "khong"): 3.5,
    ("hiểu", "roi"): 3.5, ("hiểu", "ý"): 3.5,
    ("nước", "ngot"): 3.8, ("nước", "da"): 3.6, ("nước", "loc"): 3.8, ("nước", "cam"): 3.6,
}

# Compound collocations used to resolve accidental Telex vowel double-tap bounces
# (`aa`->`a`, `ee`->`e`, `oo`->`o`, e.g., typing 'máy ảo' fast as 'maasy aro' -> 'mấy ảo' vs 'máy ảo'!)
VOWEL_DEBOUNCE_COMPOUNDS: Set[Tuple[str, str]] = {
    ("máy", "ảo"), ("máy", "tính"), ("máy", "bay"), ("máy", "ảnh"), ("máy", "chủ"),
    ("máy", "lạnh"), ("máy", "giặt"), ("máy", "in"), ("máy", "móc"), ("máy", "chiếu"),
    ("xe", "máy"), ("thang", "máy"), ("nhà", "máy"), ("phòng", "máy"),
    ("báo", "cáo"), ("cá", "nhân"), ("quá", "trình"), ("giá", "trị"), ("khá", "năng"),
    ("nghe", "lời"), ("trả", "lời"), ("nói", "lời"), ("vâng", "lời"), ("xin", "lỗi"),
    ("vấn", "đề"), ("cơ", "hội"), ("thời", "gian"), ("thời", "tiết"), ("mọi", "người"),
    ("trời", "đất"),
}

# Ghost toneless modified-vowel typos produced when UniKey/EVKey is ON and the tone key is missed
UNIKEY_MISSED_TONE_WORDS: Dict[str, str] = {
    "trơi": "trời",
    "rôi": "rồi",
}
UNIKEY_MISSED_TONE_BIGRAMS: Dict[Tuple[str, str], str] = {
    ("bây", "giơ"): "giờ",
    ("bao", "giơ"): "giờ",
}

# Closed-class inventory of genuine Vietnamese syllables with rhymes `ươi, ươn, ươm, ươp, ươt`.
# Any other combinatorially valid `ươ*` syllable (e.g. `mưới`, `vưới`, `thười`, `lướp`, `hượp`, `hươn`, `đươn`, `sướm`)
# occurs when UniKey/EVKey is ON and `w` is pressed BEFORE `o` (`m+w+o+i+s` -> `mưới` instead of `mới`!).
REAL_UO_HORN_SYLLABLES: Set[str] = {
    # ươi
    "ươi", "đười", "bươi", "bưởi", "chưởi", "cười", "cưới", "cưỡi", "dưới", "gưởi",
    "lười", "lưới", "lưỡi", "mươi", "mười", "ngươi", "người",
    "rươi", "rưới", "rười", "rưỡi", "rượi", "sưởi", "tươi", "tưới",
    # ươn
    "ưỡn", "đườn", "đưỡn", "bươn", "chườn", "lươn", "lườn", "lượn",
    "mướn", "mượn", "rướn", "rườn", "sườn", "trườn", "vươn", "vướn", "vườn",
    # ươm
    "ươm", "ướm", "bướm", "cườm", "đượm", "gươm", "gườm", "lườm", "lượm", "nườm", "rườm", "tươm",
    # ươp
    "ướp", "cướp", "mướp", "nượp", "tướp",
    # ươt
    "ướt", "khướt", "lướt", "lượt", "mướt", "mượt", "rượt", "sượt", "thướt", "trượt", "vượt",
}

# Closed-class inventory of genuine Vietnamese syllables with rhymes `ưc, ưp`.
# Any other `ưc/ưp` syllable (e.g. `nhực`, `phực`, `tực`, `gực`, `lức`, `giứp`, `chựp`)
# occurs when UniKey/EVKey is ON and stray `w` adds a horn to `u` (`nhục` -> `nhực`, `giúp` -> `giứp`).
REAL_UC_UP_SYLLABLES: Set[str] = {
    "ức", "ực", "bức", "bực", "chức", "chực", "cức", "cực", "đức", "đực", "hực",
    "lực", "mức", "mực", "ngực", "nhức", "nức", "nực", "phức", "rức", "rực",
    "sức", "sực", "thức", "thực", "trực", "tức", "vức", "vực", "xức",
    "hựp", "bựp",
}


def _fix_unikey_horn_typo(low: str) -> Optional[str]:
    """Repair UniKey/EVKey `w`-before-`o` (`mưới`->`mới`) and stray-`w` horn (`nhực`->`nhục`) ghost syllables."""
    parsed = parse_syllable(low)
    if parsed is None:
        return None
    onset, rhyme, tone_id = parsed

    # 1. `w` typed before `o` in UniKey: `<onset>+w+o...` -> `<onset>ư+o...` (`mưới` -> `mới`, `lướp` -> `lớp`)
    if rhyme in ("ươi", "ươn", "ươm", "ươp", "ươt") and low not in REAL_UO_HORN_SYLLABLES:
        cand = onset + apply_tone_to_rhyme(rhyme[1:], tone_id, onset=onset)
        if is_valid_vietnamese_syllable(cand):
            return cand

    # 2. Stray `w` horn on `-uc` / `-up` in UniKey (`nhực` -> `nhục`, `phực` -> `phục`, `lức` -> `lúc`, `giứp` -> `giúp`)
    if rhyme in ("ưc", "ưp") and low not in REAL_UC_UP_SYLLABLES:
        cand = onset + apply_tone_to_rhyme("u" + rhyme[1:], tone_id, onset=onset)
        if is_valid_vietnamese_syllable(cand):
            return cand

    return None


def _vowel_modifier_variants_keep_tone(word: str) -> List[str]:
    """Generate same-tone vowel-modifier alternatives (`â<->ă<->a`, `ê<->e`, `ô<->ơ<->o`, `ư<->u`), e.g. `'mấy'->'máy'`, `'lồi'->'lời'`, `'đát'->'đất'`."""
    remap: Dict[str, Tuple[str, ...]] = {
        "â": ("a", "ă"),
        "ă": ("a", "â"),
        "a": ("â", "ă"),
        "ê": ("e",),
        "e": ("ê",),
        "ô": ("ơ", "o"),
        "ơ": ("ô", "o"),
        "o": ("ô", "ơ"),
        "ư": ("u",),
    }
    out: List[str] = []
    chars = list(word)
    for i, ch in enumerate(chars):
        if ch in CHAR_TO_VOWEL_TONE:
            base_v, tone_id = CHAR_TO_VOWEL_TONE[ch]
            if base_v in remap:
                for alt_v in remap[base_v]:
                    mut = list(chars)
                    mut[i] = VOWEL_TONE_TABLE[alt_v][tone_id]
                    out.append("".join(mut))
                break
    return out

_TOKEN_RE = re.compile(r"([A-Za-zÀ-ỹà-ỹĐđ0-9_@#/:\.-]+)|(\s+|[^\w\s])", re.UNICODE)
_VIQR_TRAIL_RE = re.compile(r"(?<![`\w])([A-Za-z]{2,6})(`|~)(?=\s|$|[,\.\!\?])")
_REPEAT_TONE_RE = re.compile(r"^([a-z]{1,6}?)([sfrxj])\2+$")


def _has_explicit_telex_struct(low: str) -> bool:
    if any(pat in low for pat in ("aa", "ee", "oo", "aw", "ow", "uw", "dd")):
        return True
    if low.startswith("d") and low.count("d") >= 2:
        return True
    return False


class TelexKeystrokePreprocessor:
    """Safe pre-SLM deterministic Telex composer, transposition fixer & truncated-syllable completer."""

    def __init__(self, lexicon: Optional[Dict[str, float]] = None) -> None:
        self.lexicon = lexicon or build_syllable_lexicon()
        self.ascii_max_freq: Dict[str, float] = {}
        # Index mapping truncated accented string -> list of valid full syllables!
        # Covers:
        #   - 1-character deletion anywhere in a valid accented syllable ('liệu' -> 'liệ', 'nhưng' -> 'nhưg'/'nhưn', 'thích' -> 'thíc')
        #   - 2-character digraph coda deletion ('trường' -> 'trườ', 'nghiêng' -> 'nghiê', 'chương' -> 'chươ')
        self.truncated_index: Dict[str, List[str]] = {}

        for syl, freq in self.lexicon.items():
            asc = strip_all_diacritics(syl)
            if freq > self.ascii_max_freq.get(asc, 0.0):
                self.ascii_max_freq[asc] = freq

            # Only index genuinely common conversational/standard syllables (freq >= 7.0 or curated)
            # so missing-character completion NEVER invents obscure archaic syllables!
            if freq >= 7.0 or syl in HIGH_FREQ_SYLLABLES:
                self._index_truncations_of_syllable(syl)

        self.lid = BilingualLanguageIdentifier(lexicon=self.lexicon)

    def _index_truncations_of_syllable(self, syl: str) -> None:
        # 1. Single-character deletions (keep len >= 2 and must retain non-ASCII diacritics)
        if len(syl) >= 3:
            for i in range(len(syl)):
                trunc = syl[:i] + syl[i + 1 :]
                if not trunc.isascii() and not is_valid_vietnamese_syllable(trunc):
                    bucket = self.truncated_index.setdefault(trunc, [])
                    if syl not in bucket:
                        bucket.append(syl)

        # 2. Digraph coda truncation ('ng', 'nh', 'ch' dropped at the end: e.g. 'trường' -> 'trườ')
        if len(syl) >= 4 and syl.endswith(("ng", "nh", "ch")):
            trunc2 = syl[:-2]
            if not trunc2.isascii() and not is_valid_vietnamese_syllable(trunc2):
                bucket = self.truncated_index.setdefault(trunc2, [])
                if syl not in bucket:
                    bucket.append(syl)

    def is_untouched_token(self, token: str) -> bool:
        low = normalize_nfc(token.lower())
        if len(low) <= 1 or not all(ch.isalpha() for ch in low):
            return True
        if (
            low in PROTECTED_CODE_SWITCH_WORDS
            or low in PRESERVED_TEENCODE_TOKENS
            or low in LOANWORD_NO_SPLIT
            or low in EXTRA_SLANG_KEEP
            or is_english_word(low)
        ):
            return True
        if is_valid_vietnamese_syllable(low):
            return True
        if low in self.ascii_max_freq:
            return True
        return False

    def _standalone_unit_score(self, token: str) -> Optional[float]:
        """Return plausibility score (>= 8.0 for common units) if `token` is a clean standalone unit, else None.

        Used by Spacebar Boundary-Shift Re-Alignment (`al af` -> `a laf`, `la fai` -> `laf ai`):
        broken fragments like `'al'`, `'dih'`, `'fai'`, `'gbieets'` return `None`!
        """
        low = normalize_nfc(token.lower())
        if not low or not all(ch.isalpha() for ch in low):
            return None

        # 1. Protected English / tech / loanwords (only len >= 2 so single letters like 'l' don't sneak in)
        if len(low) >= 2 and (
            low in PROTECTED_CODE_SWITCH_WORDS
            or low in LOANWORD_NO_SPLIT
            or low in EXTRA_SLANG_KEEP
            or is_english_word(low)
        ):
            return 9.0

        # 2. Preserved Vietnamese chat teencode & pronouns ('a', 'e', 't', 'm', 'ko', 'dc', 'hk', 'v', 'k'...)
        if low in PRESERVED_TEENCODE_TOKENS:
            # Give common 1-char pronouns/particles solid score; rare 1-char abbreviations slightly lower
            if len(low) == 1:
                return 9.2 if low in ("a", "e", "t", "m", "k", "v", "r", "j", "z") else 8.2
            return 9.3

        # 3. Single-letter ASCII tokens not in teencode: only genuine Vietnamese 1-vowel syllables ('o'->ở, 'u'->ừ, 'y'->ý)
        if len(low) == 1:
            if not low.isascii() and is_valid_vietnamese_syllable(low):
                return self.lexicon.get(low, 8.5)
            if low in ("o", "u", "y"):
                return 8.3
            return None

        # 4. Valid Vietnamese syllable OR ASCII-stripped syllable root ('di'->'đi'=9.7, 'da'->'đã'=9.6!)
        if not low.isascii():
            if is_valid_vietnamese_syllable(low):
                return self.lexicon.get(low, 4.2)
            return None

        if low in self.ascii_max_freq:
            return max(self.lexicon.get(low, 0.0), self.ascii_max_freq[low])

        if is_valid_vietnamese_syllable(low):
            return self.lexicon.get(low, 4.2)

        # 6. Raw Telex that composes cleanly into ONE valid Vietnamese syllable ('laf'->'là', 'hocj'->'học', 'cujc'->'cục', 'aro'->'ảo')
        if low.isascii():
            comp = compose_telex(low)
            if comp != low and is_valid_vietnamese_syllable(comp) and not self._is_likely_dropped_w_typo(low, comp):
                return max(self.lexicon.get(comp, 4.2), 8.2)

        return None

    def _is_likely_dropped_w_typo(self, raw_low: str, composed: str) -> bool:
        """Return True ONLY if `raw_low` composes into a rare word (`phỏ`=4.2) while adding `'w'` yields a very common word (`phở`=9.0).

        Prevents locking `'phor'` into rare `'phỏ'`, while allowing ALL normal valid Telex words
        like `'cujc'`->`'cục'`, `'aro'`->`'ảo'`, `'tajm'`->`'tạm'` to compose deterministically!
        """
        if _has_explicit_telex_struct(raw_low):
            return False
        comp_freq = self.lexicon.get(composed, 4.2)
        if comp_freq >= 6.8:
            return False
        if any(v in raw_low for v in ("o", "u", "a")):
            with_w = compose_telex(raw_low + "w")
            if with_w != composed and is_valid_vietnamese_syllable(with_w):
                if self.lexicon.get(with_w, 4.2) - comp_freq >= 3.5:
                    return True
        return False

    def _trim_extra_char(self, invalid_composed: str, raw_low: str) -> Optional[str]:
        """Recover ONLY from a genuine echoed/repeated keystroke in Telex (e.g., `'dudnjgu'` -> `'đụngu'` -> `'đụng'`, `'muooons'` -> `'muốn'`).

        Strict safety rules:
        1. The dropped character MUST already appear elsewhere in the syllable (genuine key echo/bounce),
           so single-key substitutions like `'tieengd'` (`'d'` not in `'tiêng'`) are NEVER wrongly stripped!
        2. Never break intentional 2-char Telex pairs (`aa`, `ee`, `oo`, `dd`) unless typed 3+ times (`ooo` in `'muooons'`).
        """
        candidates: List[Tuple[float, str]] = []

        # 1. Delete 1 echoed character from `invalid_composed` (e.g. 'đụngu' -> drop trailing echoed 'u' -> 'đụng')
        if len(invalid_composed) >= 4:
            for i in range(len(invalid_composed)):
                trimmed = invalid_composed[:i] + invalid_composed[i + 1 :]
                if not trimmed.isascii() and is_valid_vietnamese_syllable(trimmed):
                    dropped_asc = strip_all_diacritics(invalid_composed[i])
                    rem_asc = strip_all_diacritics(trimmed)
                    if dropped_asc in rem_asc:
                        tail_bonus = 0.6 if i == len(invalid_composed) - 1 else 0.0
                        candidates.append((self.lexicon.get(trimmed, 4.2) + tail_bonus, trimmed))

        # 2. Delete 1 triple-bounced or non-adjacent echoed character in raw ASCII Telex ('muooons' -> 'muoons' -> 'muốn')
        if len(raw_low) >= 5:
            for i in range(len(raw_low)):
                ch = raw_low[i]
                # Protect valid 2-letter Telex modifiers ('aa', 'ee', 'oo', 'dd') unless bounced >= 3 times
                if ch in "aeod" and raw_low.count(ch) < 3:
                    continue
                r_trim = raw_low[:i] + raw_low[i + 1 :]
                if ch in r_trim:
                    c_trim = compose_telex(r_trim)
                    if c_trim != r_trim and not c_trim.isascii() and is_valid_vietnamese_syllable(c_trim):
                        candidates.append((self.lexicon.get(c_trim, 4.2) + 0.5, c_trim))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

    def realign_space_pair(self, left_tok: str, right_tok: str) -> Optional[Tuple[str, str, str]]:
        """Fix Spacebar Boundary-Shift errors between two adjacent tokens (`k = 1` or `2` chars).

        Examples:
          - Right-shift (Space pressed late):
              `('al', 'af')`      -> `('a', 'laf')`       ('gọi a là')
              `('dih', 'ocj')`    -> `('di', 'hocj')`     ('đi học')
              `('tkh', 'oong')`   -> `('t', 'khoong')`    ('t không')
          - Left-shift (Space pressed early):
              `('la', 'fai')`     -> `('laf', 'ai')`      ('là ai')
              `('khoon', 'gbieets')` -> `('khoong', 'bieets')` ('không biết')
              `('nhu', 'wvaayj')` -> `('nhuw', 'vaayj')`  ('như vậy')
        """
        if not (left_tok.isalpha() and right_tok.isalpha()):
            return None

        s_left = self._standalone_unit_score(left_tok)
        s_right = self._standalone_unit_score(right_tok)

        # Strict guard: if BOTH tokens are already clean common units (>= 7.8), NEVER shift!
        if s_left is not None and s_left >= 7.8 and s_right is not None and s_right >= 7.8:
            return None

        best_pair: Optional[Tuple[str, str]] = None
        # Baseline score if we don't shift (penalize broken `None` side heavily as 0.0)
        baseline_total = (s_left or 0.0) + (s_right or 0.0)
        best_score = max(baseline_total + 2.5, 16.4)  # Require strong average >= 8.2 on BOTH shifted words!

        # Candidate A: Right-shift k = 1, 2 chars from end of `left_tok` onto start of `right_tok`
        for k in (1, 2):
            if len(left_tok) > k:
                new_l = left_tok[:-k]
                new_r = left_tok[-k:] + right_tok
                sl = self._standalone_unit_score(new_l)
                sr = self._standalone_unit_score(new_r)
                if sl is not None and sl >= 8.0 and sr is not None and sr >= 8.0:
                    tot = sl + sr - (0.25 if k == 2 else 0.0)
                    if tot > best_score:
                        best_score = tot
                        best_pair = (new_l, new_r)

        # Candidate B: Left-shift k = 1, 2 chars from start of `right_tok` onto end of `left_tok`
        for k in (1, 2):
            if len(right_tok) > k:
                new_l = left_tok + right_tok[:k]
                new_r = right_tok[k:]
                sl = self._standalone_unit_score(new_l)
                sr = self._standalone_unit_score(new_r)
                if sl is not None and sl >= 8.0 and sr is not None and sr >= 8.0:
                    tot = sl + sr - (0.25 if k == 2 else 0.0)
                    if tot > best_score:
                        best_score = tot
                        best_pair = (new_l, new_r)

        if best_pair is not None:
            nl, nr = best_pair
            note = f"Căn lại dấu cách: '{left_tok} {right_tok}' -> '{nl} {nr}'"
            return nl, nr, note
        return None

    def _complete_truncated(
        self,
        incomplete_syl: str,
        prev_word: str = "",
        next_word: str = "",
    ) -> Optional[str]:
        """Resolve an incomplete accented Vietnamese syllable ('liệ', 'đượ', 'ngườ', 'muố', 'việ') using context."""
        cands = self.truncated_index.get(incomplete_syl)
        if not cands:
            return None

        prev_asc = strip_all_diacritics(prev_word.lower()) if prev_word else ""
        next_asc = strip_all_diacritics(next_word.lower()) if next_word else ""
        next_low = normalize_nfc(next_word.lower()) if next_word else ""

        best_syl = cands[0]
        best_score = -1e9
        for cand in cands:
            sc = self.lexicon.get(cand, 4.2)
            if prev_asc:
                sc += TRUNCATED_CONTEXT_LEFT.get((prev_asc, cand), 0.0)
            if next_asc:
                sc += TRUNCATED_CONTEXT_RIGHT.get((cand, next_asc), 0.0)
            if next_low and next_low != next_asc:
                sc += TRUNCATED_CONTEXT_RIGHT.get((cand, next_low), 0.0)
            # Mild preference for missing final character (most natural fast-typing drop: 'liệ'->'liệu')
            # over missing initial/middle character
            if cand.startswith(incomplete_syl):
                sc += 0.45
            if sc > best_score:
                best_score = sc
                best_syl = cand

        return best_syl

    def _complete_stop_coda_tone(
        self,
        toneless_stop_syl: str,
        prev_word: str = "",
        next_word: str = "",
    ) -> Optional[str]:
        """Recover missed tone (`sắc` vs `nặng`) when UniKey/EVKey is ON and a stop-coda word has no tone (`đươc`->`được`, `biêt`->`biết`, `viêc`->`việc`)."""
        if not toneless_stop_syl.endswith(("c", "ch", "p", "t")):
            return None
        toneless, tone_id = strip_tone_only(toneless_stop_syl)
        if tone_id != 0:
            return None

        prev_asc = strip_all_diacritics(prev_word.lower()) if prev_word else ""
        next_asc = strip_all_diacritics(next_word.lower()) if next_word else ""
        best_syl: Optional[str] = None
        best_score = -1e9
        for cand_tone in (2, 5):  # sắc (2), nặng (5)
            # Split onset from rhyme via vowel start
            v_indices = [i for i, ch in enumerate(toneless) if ch in VOWEL_TONE_TABLE]
            if not v_indices:
                return None
            v0 = v_indices[0]
            # Keep 'qu' or 'gi' onset intact if applicable
            if v0 >= 1 and toneless[: v0 + 1] in ("qu", "gi") and len(v_indices) >= 2:
                v0 = v_indices[1]
            cand = toneless[:v0] + apply_tone_to_rhyme(toneless[v0:], cand_tone, onset=toneless[:v0])
            if is_valid_vietnamese_syllable(cand):
                sc = self.lexicon.get(cand, 4.2)
                if prev_asc:
                    sc += TRUNCATED_CONTEXT_LEFT.get((prev_asc, cand), 0.0)
                if next_asc:
                    sc += TRUNCATED_CONTEXT_RIGHT.get((cand, next_asc), 0.0)
                if sc > best_score:
                    best_score = sc
                    best_syl = cand
        return best_syl

    def preprocess_token(
        self,
        token: str,
        prev_word: str = "",
        next_word: str = "",
    ) -> Tuple[str, Optional[str]]:
        """Preprocess a single token with optional left/right neighbor words."""
        clean = normalize_nfc(token)
        low = clean.lower()

        # 0. Reverse-IME English recovery (`mêting`->`meeting`, `rêviư`->`review`, `ưeb`->`web`, `ưao`->`wao`)
        if low in UNAMBIGUOUS_REVERSE_IME_MAP:
            res = _match_case(clean, UNAMBIGUOUS_REVERSE_IME_MAP[low])
            return res, f"Khôi phục tiếng Anh dính Telex: '{clean}' -> '{res}'"

        # 0b. VNI digit keystrokes (`d9i`->`đi`, `ho5c`->`học`, `tie61ng`->`tiếng`)
        if clean.isascii() and any(c.isdigit() for c in low) and any(c.isalpha() for c in low):
            vni_comp = compose_vni_token(low)
            if vni_comp != low:
                res = _match_case(clean, vni_comp)
                return res, f"VNI: '{clean}' -> '{res}'"

        # 0c. Expressive trailing Telex tone-key hold (`mafff` -> `maf` -> `mà`)
        if low.isascii():
            m_rep = _REPEAT_TONE_RE.match(low)
            if m_rep:
                collapsed = m_rep.group(1) + m_rep.group(2)
                rep_comp = compose_telex(collapsed)
                if rep_comp != collapsed and is_valid_vietnamese_syllable(rep_comp):
                    res = _match_case(clean, rep_comp)
                    return res, f"Gỡ kéo dài phím dấu: '{clean}' -> '{res}'"

        # Check ghost UniKey typos BEFORE untouched check ('trơi'->'trời', 'mưới'->'mới', 'nhực'->'nhục')
        if not low.isascii():
            prev_low = normalize_nfc(prev_word.lower()) if prev_word else ""
            if low in UNIKEY_MISSED_TONE_WORDS:
                res = _match_case(clean, UNIKEY_MISSED_TONE_WORDS[low])
                return res, f"Khôi phục dấu thanh (UniKey): '{clean}' -> '{res}'"
            if (prev_low, low) in UNIKEY_MISSED_TONE_BIGRAMS:
                res = _match_case(clean, UNIKEY_MISSED_TONE_BIGRAMS[(prev_low, low)])
                return res, f"Khôi phục dấu thanh (UniKey): '{clean}' -> '{res}'"
            dehorned = _fix_unikey_horn_typo(low)
            if dehorned is not None:
                res = _match_case(clean, dehorned)
                return res, f"Sửa nhầm dấu móc UniKey: '{clean}' -> '{res}'"

        if self.is_untouched_token(clean):
            return clean, None

        # Branch A: Already contains non-ASCII Vietnamese diacritics, YET violates syllable structure!
        # Examples: 'liệ', 'đượ', 'ngườ', 'muố', 'trườ', 'việ', 'nhưg', 'thíc' OR stop-coda 'đươc', 'biêt', 'viêc'
        if not low.isascii():
            toned_stop = self._complete_stop_coda_tone(low, prev_word=prev_word, next_word=next_word)
            if toned_stop is not None:
                res = _match_case(clean, toned_stop)
                return res, f"Khôi phục dấu thanh (UniKey): '{clean}' -> '{res}'"
            completed = self._complete_truncated(low, prev_word=prev_word, next_word=next_word)
            if completed is not None:
                res = _match_case(clean, completed)
                return res, f"Khôi phục thiếu chữ: '{clean}' -> '{res}'"
            return clean, None

        # Branch B: Pure ASCII input -> try exact Telex composition first
        composed = compose_telex(low)
        if composed != low and is_valid_vietnamese_syllable(composed):
            if not self._is_likely_dropped_w_typo(low, composed):
                res = _match_case(clean, composed)
                return res, f"Telex: '{clean}' -> '{res}'"

        # Branch C: 1-Adjacent-Character Transposition Recovery FIRST ('thsuw'->'thứ', 'giwof'->'giờ', 'ngihx'->'nghĩ')
        best_telex_syl: Optional[str] = None
        best_telex_freq = -1.0
        for i in range(len(low) - 1):
            if low[i] == low[i + 1]:
                continue
            swapped = low[:i] + low[i + 1] + low[i] + low[i + 2 :]
            comp = compose_telex(swapped)
            if comp != swapped and is_valid_vietnamese_syllable(comp):
                if not self._is_likely_dropped_w_typo(swapped, comp):
                    fq = self.lexicon.get(comp, 4.2)
                    if fq > best_telex_freq:
                        best_telex_freq = fq
                        best_telex_syl = comp

        if best_telex_syl is not None:
            res = _match_case(clean, best_telex_syl)
            return res, f"Đảo phím Telex: '{clean}' -> '{res}'"

        # Branch D: Echoed Extra-Char Trimming ('dudnjgu'->'đụng', 'muooons'->'muốn') & Truncated Completion ('lieej'->'liệu')
        if composed != low and not composed.isascii():
            trimmed = self._trim_extra_char(composed, low)
            if trimmed is not None:
                res = _match_case(clean, trimmed)
                return res, f"Bỏ phím dư Telex: '{clean}' -> '{res}'"
            # Avoid completing 'chaas' alone if next_word starts with the split consonant ('chaas tB' -> let SLM/space handle!)
            if not (next_word and len(next_word) >= 2 and next_word[0].islower() and next_word[1].isupper()):
                completed = self._complete_truncated(composed, prev_word=prev_word, next_word=next_word)
                if completed is not None:
                    res = _match_case(clean, completed)
                    return res, f"Khôi phục thiếu chữ Telex: '{clean}' -> '{composed}' -> '{res}'"

        # Branch E: Swapped plain unaccented syllable -> valid high-freq ASCII root ('trio' -> 'troi')
        best_ascii: Optional[str] = None
        best_ascii_freq = 8.4
        for i in range(len(low) - 1):
            if low[i] == low[i + 1]:
                continue
            swapped = low[:i] + low[i + 1] + low[i] + low[i + 2 :]
            fq = self.ascii_max_freq.get(swapped, 0.0)
            if fq > best_ascii_freq:
                best_ascii_freq = fq
                best_ascii = swapped

        if best_ascii is not None:
            res = _match_case(clean, best_ascii)
            return res, f"Khôi phục đảo phím: '{clean}' -> '{res}'"

        return clean, None

    def realign_sentence_spaces(self, text: str) -> Tuple[str, List[str]]:
        """Pass 1: Fix Spacebar Boundary-Shift errors across adjacent whitespace-separated words."""
        parts: List[Tuple[bool, str]] = []
        for m in _TOKEN_RE.finditer(normalize_nfc(text)):
            word_part, sep_part = m.group(1), m.group(2)
            if word_part is not None:
                parts.append((True, word_part))
            elif sep_part is not None:
                parts.append((False, sep_part))

        word_indices = [idx for idx, (is_w, _) in enumerate(parts) if is_w]
        words = [parts[idx][1] for idx in word_indices]
        if self.lid.is_predominantly_english(text):
            return normalize_nfc(text), []
        en_tags = self.lid.tag_tokens(words)
        notes: List[str] = []
        out_parts = list(parts)

        for w_pos in range(len(word_indices) - 1):
            if en_tags[w_pos] == "EN" or en_tags[w_pos + 1] == "EN":
                continue
            idx_a = word_indices[w_pos]
            idx_b = word_indices[w_pos + 1]
            between = "".join(parts[k][1] for k in range(idx_a + 1, idx_b))
            if not between.strip():
                shifted = self.realign_space_pair(words[w_pos], words[w_pos + 1])
                if shifted is not None:
                    nl, nr, shift_note = shifted
                    words[w_pos] = nl
                    words[w_pos + 1] = nr
                    out_parts[idx_a] = (True, nl)
                    out_parts[idx_b] = (True, nr)
                    notes.append(shift_note)

        return "".join(tok for _, tok in out_parts), notes

    def preprocess_sentence(self, text: str) -> Tuple[str, List[str]]:
        """Apply VIQR normalization, space re-alignment, Telex/VNI/Reverse-IME & truncated-syllable recovery."""
        norm_in = normalize_nfc(text)
        # Fast exit for pure/predominantly English sentences (unless containing Reverse-IME corrupted words)
        if self.lid.is_predominantly_english(norm_in) and not any(
            w.lower() in UNAMBIGUOUS_REVERSE_IME_MAP for w in norm_in.split()
        ):
            return norm_in, []
        viqr_notes: List[str] = []

        def _viqr_sub(m: re.Match[str]) -> str:
            stem, mark = m.group(1), m.group(2)
            t_key = "f" if mark == "`" else "x"
            cand = compose_telex((stem + t_key).lower())
            if is_valid_vietnamese_syllable(cand):
                fixed_v = _match_case(stem, cand)
                viqr_notes.append(f"VIQR: '{stem}{mark}' -> '{fixed_v}'")
                return fixed_v
            return m.group(0)

        norm_in = _VIQR_TRAIL_RE.sub(_viqr_sub, norm_in)
        aligned_text, space_notes = self.realign_sentence_spaces(norm_in)
        notes = viqr_notes + space_notes
        parts: List[Tuple[bool, str]] = []
        for m in _TOKEN_RE.finditer(aligned_text):
            word_part, sep_part = m.group(1), m.group(2)
            if word_part is not None:
                parts.append((True, word_part))
            elif sep_part is not None:
                parts.append((False, sep_part))

        word_indices = [idx for idx, (is_w, _) in enumerate(parts) if is_w]
        words = [parts[idx][1] for idx in word_indices]
        en_tags = self.lid.tag_tokens(words)
        out_parts = list(parts)

        # Pass 2: Token-level Telex composition, transposition recovery & truncated syllable completion
        raw_snapshot = list(words)
        for w_pos, part_idx in enumerate(word_indices):
            if en_tags[w_pos] == "EN":
                # Freeze English island tokens ('how', 'does', 'why', 'it', 'work', 'transaction')!
                continue
            prev_w = words[w_pos - 1] if w_pos > 0 else ""
            next_w = words[w_pos + 1] if w_pos + 1 < len(words) else ""
            fixed, note = self.preprocess_token(words[w_pos], prev_word=prev_w, next_word=next_w)
            out_parts[part_idx] = (True, fixed)
            words[w_pos] = fixed
            if note:
                notes.append(note)

        # Pass 3: Contextual Vowel Double-Tap Debounce (works BOTH for raw Telex 'maasy aro' AND UniKey-ON 'mấy ảo' => 'máy ảo'!)
        for w_pos, part_idx in enumerate(word_indices):
            if en_tags[w_pos] == "EN":
                continue
            raw_low = raw_snapshot[w_pos].lower()
            curr_low = words[w_pos].lower()
            debounced_cands: List[str] = []
            if raw_low.isascii():
                for dbl, sgl in (("aa", "a"), ("ee", "e"), ("oo", "o")):
                    if dbl in raw_low:
                        debounced_cands.append(compose_telex(raw_low.replace(dbl, sgl, 1)))
            else:
                debounced_cands.extend(_vowel_modifier_variants_keep_tone(curr_low))

            for debounced_syl in debounced_cands:
                if debounced_syl != curr_low and is_valid_vietnamese_syllable(debounced_syl):
                    prev_low = words[w_pos - 1].lower() if w_pos > 0 else ""
                    next_low = words[w_pos + 1].lower() if w_pos + 1 < len(words) else ""
                    if (
                        (prev_low, debounced_syl) in VOWEL_DEBOUNCE_COMPOUNDS
                        or (debounced_syl, next_low) in VOWEL_DEBOUNCE_COMPOUNDS
                    ) and not (
                        (prev_low, curr_low) in VOWEL_DEBOUNCE_COMPOUNDS
                        or (curr_low, next_low) in VOWEL_DEBOUNCE_COMPOUNDS
                    ):
                        fixed_db = _match_case(raw_snapshot[w_pos], debounced_syl)
                        words[w_pos] = fixed_db
                        out_parts[part_idx] = (True, fixed_db)
                        notes.append(f"Gỡ nhầm mũ/móc nguyên âm: '{raw_snapshot[w_pos]}' -> '{fixed_db}'")
                        break

        return "".join(tok for _, tok in out_parts), notes

    def demote_suspect_unikey_modifiers(self, text: str) -> str:
        """Selectively strip diacritics from rare modified-vowel syllables (`lồi`, `thồng`, `tôn`, `trôn`, `vân`)
        ONLY when their ASCII root has a high-frequency everyday competitor (`>= 8.8`), allowing a neural SLM
        (`Sailor2-1B`) to contextually disambiguate real-word UniKey slips (`nghe lồi` -> `nghe lời`, while
        preserving `mặt đường lồi lõm` -> `mặt đường lồi lõm` and mid-sentence proper names like `chị Vân`).
        """
        parts: List[Tuple[bool, str]] = []
        for m in _TOKEN_RE.finditer(normalize_nfc(text)):
            word_part, sep_part = m.group(1), m.group(2)
            if word_part is not None:
                parts.append((True, word_part))
            elif sep_part is not None:
                parts.append((False, sep_part))

        word_indices = [idx for idx, (is_w, _) in enumerate(parts) if is_w]
        out_parts = list(parts)

        for w_pos, part_idx in enumerate(word_indices):
            tok = parts[part_idx][1]
            # Never demote mid-sentence capitalized proper names ('chị Vân', 'anh Tôn', 'bạn Khôi')
            if w_pos > 0 and tok[0].isupper():
                continue
            low = tok.lower()
            if low.isascii():
                continue
            parsed = parse_syllable(low)
            if parsed is None:
                continue
            _, rhyme, tone_id = parsed
            has_mod_vowel = any(v in rhyme for v in ("ă", "â", "ê", "ô", "ơ", "ư"))
            if self.lexicon.get(low, 4.2) <= 4.5:
                asc = strip_all_diacritics(low)
                max_fq = self.ascii_max_freq.get(asc, 0.0)
                # Modified-vowel slips (`lồi`->`loi`, `thồng`->`thong`) OR plain-vowel tone slips (`vảo`->`vao`)
                if (has_mod_vowel and max_fq >= 8.8) or (not has_mod_vowel and tone_id != 0 and max_fq >= 9.1):
                    out_parts[part_idx] = (True, _match_case(tok, asc))

        return "".join(tok for _, tok in out_parts)


def _match_case(orig: str, target: str) -> str:
    if not orig or not target:
        return target
    if orig.isupper() and len(orig) > 1:
        return target.upper()
    if orig[0].isupper():
        return target[0].upper() + target[1:]
    return target

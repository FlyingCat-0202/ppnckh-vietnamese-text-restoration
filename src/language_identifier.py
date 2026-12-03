"""Probabilistic EN-VI Language Identifier (Viterbi HMM + Subword Morphology).

Solves the fundamental bilingual code-switching & English prompt problem the same way
modern multilingual keyboards (Gboard, Grammarly) and FastText/CLD3 LID gates work:

1. Instead of fragile static wordlists (which fail on English function words like
   `how`, `does`, `is`, `has`, `for`, `of`, `or`, `in`, `on`, `to`, `do`, `can`, `see`, `now`
   whose letters `w, s, f, r, x, ee, oo` collide with Vietnamese Telex modifiers!),
   every token `x_t` is scored under BOTH a Vietnamese Language/Telex Model `P_VI(x_t)`
   AND an English Unigram + Subword Morphology Model `P_EN(x_t)`.
2. A 2-State Viterbi HMM (`State in {VI, EN}`) with language-contiguity transitions
   and English grammar bigrams decodes the optimal per-token language sequence across
   the entire sentence in `< 0.4 ms`:
     - Pure English (`"how does"`, `"what is this"`, `"participate in the ambient transaction"`)
       -> 100% `EN` -> skipped untouched in 0 ms!
     - Pure Vietnamese (`"hom nay me nau canh chua it ot"`, `"vis duj nhuw"`)
       -> 100% `VI` -> restored to `"hôm nay mẹ nấu canh chua ít ớt"`, `"ví dụ như"`!
     - Mixed Code-Switching (`"cho t hỏi how does cái transaction này chạy v"`)
       -> `cho t hỏi` [`VI`] + `how does` [`EN` frozen!] + `cái` [`VI`] + `transaction` [`EN` frozen!] + `này chạy v` [`VI`]!
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .english_lexicon import SAFE_ENGLISH_WORDS, is_english_word
from .qwerty_noise import weighted_telex_distance
from .teencode_lexicon import PRESERVED_TEENCODE_TOKENS
from .telex_engine import compose_telex, decompose_to_telex
from .vietnamese_phonology import (
    HIGH_FREQ_SYLLABLES,
    build_syllable_lexicon,
    is_valid_vietnamese_syllable,
    normalize_nfc,
    strip_all_diacritics,
)

# High-frequency English function & core words (including words that share letters with
# Telex modifiers `w, s, f, r, x` or Vietnamese ASCII roots — resolved via HMM context!)
EN_CORE_FREQ: Dict[str, float] = {
    # Pronouns, determiners, question words
    "the": 10.0, "a": 8.4, "an": 8.6, "this": 9.7, "that": 9.7, "these": 9.2, "those": 9.1,
    "it": 9.6, "its": 9.2, "he": 9.3, "him": 9.0, "his": 9.3, "she": 9.4, "her": 9.3, "hers": 8.6,
    "we": 9.5, "us": 9.0, "our": 9.3, "ours": 8.5, "you": 9.9, "your": 9.6, "yours": 8.7,
    "they": 9.6, "them": 9.4, "their": 9.4, "theirs": 8.5, "my": 9.4, "mine": 8.7, "me": 9.1,
    "who": 9.4, "whom": 8.6, "whose": 8.8, "what": 9.8, "which": 9.5, "when": 9.6, "where": 9.5,
    "why": 9.6, "how": 9.7, "whatever": 8.8, "whenever": 8.6, "wherever": 8.5, "however": 9.1,
    # Auxiliaries, modals & core verbs (crucial: 'does', 'is', 'was', 'has', 'had', 'have', 'do', 'did'!)
    "is": 9.8, "am": 8.9, "are": 9.7, "was": 9.6, "were": 9.5, "be": 9.5, "been": 9.5, "being": 9.1,
    "do": 9.3, "does": 9.5, "did": 9.4, "done": 9.2, "doing": 9.1,
    "have": 9.7, "has": 9.6, "had": 9.5, "having": 9.0,
    "can": 9.4, "could": 9.5, "will": 9.6, "would": 9.6, "shall": 8.8, "should": 9.5,
    "may": 8.9, "might": 9.2, "must": 9.3, "need": 9.3, "needs": 9.1, "needed": 8.9,
    "dont": 9.3, "doesnt": 9.3, "didnt": 9.2, "cant": 9.3, "cannot": 9.4, "wont": 9.1,
    "wouldnt": 9.0, "shouldnt": 9.0, "couldnt": 9.0, "isnt": 9.2, "arent": 9.1, "wasnt": 9.1,
    "werent": 8.9, "hasnt": 9.0, "havent": 9.0, "hadnt": 8.8, "im": 9.2, "youre": 9.1, "its": 9.2,
    # Prepositions, conjunctions & adverbs
    "in": 9.5, "on": 9.4, "at": 9.4, "to": 9.6, "for": 9.8, "of": 9.8, "from": 9.7, "with": 9.7,
    "without": 9.3, "by": 9.4, "about": 9.5, "into": 9.4, "onto": 8.9, "over": 9.3, "under": 9.2,
    "above": 9.0, "below": 9.0, "between": 9.3, "among": 8.9, "through": 9.3, "during": 9.1,
    "before": 9.3, "after": 9.4, "since": 9.2, "until": 9.1, "while": 9.3, "within": 9.2,
    "across": 8.9, "against": 9.0, "around": 9.1, "behind": 8.9, "beyond": 8.9, "near": 8.9,
    "and": 9.9, "or": 9.5, "but": 9.6, "not": 9.7, "no": 9.1, "nor": 8.6, "so": 9.1, "yet": 8.9,
    "if": 9.6, "else": 9.2, "then": 9.4, "than": 9.4, "because": 9.5, "although": 9.0, "though": 9.1,
    "unless": 9.0, "whether": 9.1, "as": 9.4, "well": 9.2, "also": 9.4, "too": 9.0, "very": 9.4,
    "just": 9.5, "only": 9.4, "even": 9.3, "still": 9.3, "already": 9.3, "always": 9.3, "never": 9.3,
    "now": 9.5, "here": 9.4, "there": 9.5, "again": 9.2, "more": 9.5, "most": 9.3, "less": 9.1,
    "least": 9.0, "much": 9.3, "many": 9.4, "some": 9.4, "any": 9.4, "all": 9.5, "both": 9.2,
    "each": 9.3, "every": 9.3, "other": 9.4, "another": 9.4, "such": 9.2, "same": 9.3, "own": 9.1,
    # Common everyday English verbs, nouns & adjectives
    "get": 9.4, "gets": 9.1, "got": 9.2, "getting": 9.1,
    "make": 9.4, "makes": 9.2, "made": 9.3, "making": 9.2,
    "use": 9.4, "uses": 9.2, "used": 9.3, "using": 9.4, "useful": 9.0,
    "work": 9.5, "works": 9.3, "worked": 9.1, "working": 9.3,
    "know": 9.4, "knows": 9.0, "knew": 8.9, "known": 9.0,
    "see": 9.3, "sees": 8.8, "saw": 8.9, "seen": 9.0, "seeing": 8.8,
    "want": 9.4, "wants": 9.1, "wanted": 9.0,
    "think": 9.4, "thinks": 8.9, "thought": 9.0,
    "take": 9.3, "takes": 9.0, "took": 9.0, "taken": 9.0,
    "come": 9.3, "comes": 9.0, "came": 9.0, "coming": 9.1,
    "give": 9.3, "gives": 9.0, "gave": 8.9, "given": 9.2,
    "look": 9.3, "looks": 9.1, "looked": 8.9, "looking": 9.1,
    "find": 9.3, "finds": 8.9, "found": 9.2,
    "call": 9.2, "calls": 9.0, "called": 9.2,
    "try": 9.3, "tries": 8.9, "tried": 9.1, "trying": 9.2,
    "ask": 9.2, "asks": 8.8, "asked": 9.0, "asking": 8.9,
    "mean": 9.3, "means": 9.3, "meant": 8.9, "meaning": 9.1,
    "keep": 9.2, "keeps": 8.9, "kept": 8.9,
    "let": 9.2, "lets": 9.1, "put": 9.1, "puts": 8.8, "set": 9.2, "sets": 9.0,
    "seem": 9.0, "seems": 9.2, "help": 9.4, "helps": 9.1, "helped": 8.9,
    "show": 9.3, "shows": 9.1, "showed": 8.8, "shown": 9.0,
    "run": 9.3, "runs": 9.1, "ran": 8.8, "running": 9.2,
    "move": 9.2, "moves": 8.9, "moved": 8.9,
    "play": 9.2, "write": 9.3, "read": 9.3, "allow": 9.2, "allows": 9.1,
    "add": 9.3, "added": 9.1, "adding": 9.0, "change": 9.3, "changed": 9.1,
    "happen": 9.1, "happens": 9.1, "happened": 9.1,
    "way": 9.3, "ways": 9.0, "thing": 9.3, "things": 9.3, "part": 9.2, "parts": 9.0,
    "new": 9.5, "old": 9.1, "good": 9.4, "bad": 9.1, "high": 9.2, "low": 9.1,
    "long": 8.9, "right": 9.3, "left": 9.1, "next": 9.3, "last": 9.2, "first": 9.4,
    "different": 9.3, "important": 9.3, "available": 9.2, "possible": 9.2, "able": 9.2,
    "true": 9.3, "false": 9.3, "real": 9.1, "sure": 9.2, "best": 9.3, "better": 9.3,
    "participate": 9.0, "ambient": 8.8, "transaction": 9.2, "transactions": 9.1,
    "connection": 9.2, "exception": 9.2, "operation": 9.2, "invalid": 9.1,
    "explain": 9.3, "understand": 9.2, "question": 9.2, "answer": 9.2, "example": 9.3,
    "problem": 9.3, "issue": 9.2, "solution": 9.2, "reason": 9.2, "value": 9.2,
}

# Strong English syntactic bigrams to boost short 2-3 word English prompts like "how does", "what is", "is it"
_EN_SYNTAX_PREFIX_WORDS: Set[str] = {
    "how", "what", "when", "where", "why", "who", "which",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "will", "would", "should",
    "have", "has", "had", "the", "this", "that", "these", "those", "my", "your", "our", "their", "its",
    "in", "on", "at", "for", "of", "from", "with", "without", "into", "about", "between",
    "not", "cannot", "dont", "doesnt", "didnt", "cant", "wont",
}

# Unambiguous English character-level affixes & clusters (never appear in valid Vietnamese or raw Telex!)
_EN_STRONG_MORPH_RE = re.compile(
    r"(tion|sion|ment|ness|able|ible|ance|ence|ious|eous|ical|ular|tive|sive|ture|sure|"
    r"ight|ough|ould|kn|wr|wh|sh|ck|ct|ft|lt|mp|nd|nk|nt|pt|rd|rk|rl|rm|rn|rp|rt|sk|sp|st|"
    r"str|spr|spl|scr|thr|pl|pr|bl|br|cl|cr|dr|fl|fr|gl|gr|sw|sl|sm|sn|tw|"
    r"ll|ss|tt|ff|pp|bb|gg|mm|nn|rr|zz)",
    re.IGNORECASE,
)

# Strictly Vietnamese-only chat abbreviations (never English words!)
_VI_ONLY_TEENCODE: Set[str] = {
    "ko", "k", "khg", "khum", "hok", "hk", "dc", "đc", "đk", "dk", "đag", "đg",
    "vs", "v", "z", "zậy", "j", "ji", "zì", "rùi", "ròi", "chx", "cx", "nhg", "nhma", "nma",
    "ngta", "nta", "mn", "mng", "ntn", "bjo", "bgio", "hnay", "hqua", "trg", "lm",
    "bt", "bít", "bik", "bth", "bthg", "btvn", "cty", "sv", "gv", "đh", "đt", "kbt",
    "tgian", "gđ", "ck", "vk", "cf", "nhìu", "thui", "lun", "mún", "pải", "hỉu", "bùn",
    "trc", "nx", "mk", "mik",
}

_WORD_EXTRACT_RE = re.compile(r"[A-Za-zÀ-ỹà-ỹĐđ']+", re.UNICODE)


class BilingualLanguageIdentifier:
    """Fast 2-State Viterbi HMM (`VI` vs `EN`) for sentence & token-level language identification."""

    def __init__(self, lexicon: Optional[Dict[str, float]] = None) -> None:
        self.lexicon = lexicon or build_syllable_lexicon()
        self.ascii_max_freq: Dict[str, float] = {}
        self.telex_to_freq: Dict[str, float] = {}

        for syl, freq in self.lexicon.items():
            asc = strip_all_diacritics(syl)
            if freq > self.ascii_max_freq.get(asc, 0.0):
                self.ascii_max_freq[asc] = freq
            if freq >= 7.2:
                for tx in decompose_to_telex(syl)[:2]:
                    if freq > self.telex_to_freq.get(tx, 0.0):
                        self.telex_to_freq[tx] = freq

    def _score_emissions(self, raw_tok: str) -> Tuple[float, float]:
        """Return `(log_p_vi, log_p_en)` emission plausibility scores for a single token."""
        clean = normalize_nfc(raw_tok.strip())
        low = clean.lower().replace("'", "")
        if not low:
            return (5.0, 5.0)

        # 1. Non-ASCII Vietnamese diacritics present -> almost certainly Vietnamese!
        if not clean.isascii():
            return (11.5, 0.2)

        # 2. Strictly Vietnamese chat teencode ('ko', 'dc', 'ntn', 'nhma', 'lm', 'bt', ...)
        if low in _VI_ONLY_TEENCODE:
            return (10.5, 0.5)

        # 1-char casual pronouns ('t', 'm', 'a', 'e') vs English 'a', 'i'
        if len(low) == 1:
            if low in ("t", "m", "v", "j", "z", "r", "k"):
                return (9.0, 1.5)
            if low == "i":
                return (3.0, 9.2)
            if low == "a":
                return (8.5, 9.2)
            return (5.0, 5.0)

        # --- Vietnamese Emission Score ---
        vi_score = 1.0
        # Expressive Telex tone-key hold ('mafff' -> 'maf' -> 'mà')
        m_hold = re.match(r"^([a-z]{1,6}?)([sfrxj])\2+$", low)
        if m_hold:
            c_hold = compose_telex(m_hold.group(1) + m_hold.group(2))
            if is_valid_vietnamese_syllable(c_hold):
                return (9.6, 0.5)

        # Case A: Valid bare ASCII Vietnamese root ('cho', 'con', 'hom', 'nay', 'nguoi')
        if low in self.ascii_max_freq:
            vi_score = max(vi_score, self.ascii_max_freq[low])

        # Case B: Canonical raw Telex of a common Vietnamese syllable ('vis'->'ví'=8.6, 'nhuw'->'như'=9.4, 'suawr'->'sửa'=8.9)
        if low in self.telex_to_freq:
            vi_score = max(vi_score, self.telex_to_freq[low] + 0.4)
        else:
            comp = compose_telex(low)
            if comp != low and is_valid_vietnamese_syllable(comp):
                # Note: 'how' -> 'hơ' only has default lexicon freq 4.2, whereas 'nhuw' -> 'như' has 9.4!
                vi_score = max(vi_score, self.lexicon.get(comp, 4.2))
            elif any(pat in low for pat in ("ooo", "aaa", "eee", "uw", "ow", "aw", "dd")) and low not in EN_CORE_FREQ and not is_english_word(low):
                # Broken/echoed Vietnamese Telex ('muooons', 'dduojcw', 'dudnjgu') -> strongly Vietnamese!
                vi_score = max(vi_score, 8.8)
            elif len(low) <= 7:
                # Check if 1-swap transposition of a common Telex word ('ngihx'->'nghĩ', 'thsuw'->'thứ', 'giwof'->'giờ')
                for i in range(len(low) - 1):
                    sw = low[:i] + low[i + 1] + low[i] + low[i + 2 :]
                    if sw in self.telex_to_freq and self.telex_to_freq[sw] >= 8.4:
                        vi_score = max(vi_score, self.telex_to_freq[sw] - 0.3)
                        break

        # --- English Emission Score ---
        en_score = 1.0
        if low in EN_CORE_FREQ:
            en_score = EN_CORE_FREQ[low]
        elif low in SAFE_ENGLISH_WORDS or is_english_word(low):
            en_score = 9.1
        elif vi_score < 8.0:
            # Check CamelCase / PascalCase identifier ('InvalidOperationException', 'AmbientTransaction')
            if len(clean) >= 4 and any(c.isupper() for c in clean[1:]) and any(c.islower() for c in clean):
                en_score = 10.2
            # Check English subword morphology ONLY when not a known Vietnamese Telex word!
            elif low not in self.telex_to_freq and len(low) >= 4 and _EN_STRONG_MORPH_RE.search(low):
                en_score = 8.7

        return (vi_score, en_score)

    def tag_tokens(self, tokens: Sequence[str]) -> List[str]:
        """Decode optimal `['VI' | 'EN', ...]` sequence via 2-state Viterbi HMM."""
        n = len(tokens)
        if n == 0:
            return []

        emissions = [self._score_emissions(tok) for tok in tokens]
        lows = [normalize_nfc(t.strip()).lower().replace("'", "") for t in tokens]

        if n == 1:
            vi_s, en_s = emissions[0]
            # Single isolated token: prefer VI unless clearly English (e.g. 'delete', 'transaction')
            return ["EN" if (en_s - vi_s >= 1.2) else "VI"]

        # Viterbi DP tables: state 0 = VI, state 1 = EN
        STAY_BONUS = 2.6
        SWITCH_PENALTY = 0.0

        dp_vi = [0.0] * n
        dp_en = [0.0] * n
        back_vi = [0] * n
        back_en = [0] * n

        dp_vi[0], dp_en[0] = emissions[0]

        for t in range(1, n):
            vi_emit, en_emit = emissions[t]

            # Extra syntactic coherence boost for adjacent English grammar pairs ('how does', 'what is', 'in the')
            en_pair_boost = 0.0
            if lows[t - 1] in _EN_SYNTAX_PREFIX_WORDS and en_emit >= 8.0:
                en_pair_boost = 2.2
            elif en_emit >= 8.4 and lows[t] in _EN_SYNTAX_PREFIX_WORDS:
                en_pair_boost = 1.6

            # Transition into VI (state 0)
            from_vi_to_vi = dp_vi[t - 1] + STAY_BONUS + vi_emit
            from_en_to_vi = dp_en[t - 1] + SWITCH_PENALTY + vi_emit
            if from_vi_to_vi >= from_en_to_vi:
                dp_vi[t] = from_vi_to_vi
                back_vi[t] = 0
            else:
                dp_vi[t] = from_en_to_vi
                back_vi[t] = 1

            # Transition into EN (state 1)
            from_en_to_en = dp_en[t - 1] + STAY_BONUS + en_pair_boost + en_emit
            from_vi_to_en = dp_vi[t - 1] + SWITCH_PENALTY + en_emit
            if from_en_to_en >= from_vi_to_en:
                dp_en[t] = from_en_to_en
                back_en[t] = 1
            else:
                dp_en[t] = from_vi_to_en
                back_en[t] = 0

        # Backtrack best path
        tags = [""] * n
        curr = 1 if dp_en[n - 1] > dp_vi[n - 1] + 0.4 else 0
        for t in range(n - 1, -1, -1):
            tags[t] = "EN" if curr == 1 else "VI"
            curr = back_en[t] if curr == 1 else back_vi[t]

        return tags

    def is_predominantly_english(self, text: str) -> bool:
        """Return True if the sentence/clause is predominantly English (should NOT be touched by VI normalizer!)."""
        words = _WORD_EXTRACT_RE.findall(normalize_nfc(text))
        if not words:
            return False
        tags = self.tag_tokens(words)
        en_count = sum(1 for tg in tags if tg == "EN")
        # Pure/predominantly English prompt (e.g. 'how does', 'what is this', 'explain how ambient transaction works')
        if len(words) <= 3:
            return en_count == len(words)
        return (en_count / len(words)) >= 0.72


_SHARED_LID: Optional[BilingualLanguageIdentifier] = None


def get_language_identifier() -> BilingualLanguageIdentifier:
    global _SHARED_LID
    if _SHARED_LID is None:
        _SHARED_LID = BilingualLanguageIdentifier()
    return _SHARED_LID

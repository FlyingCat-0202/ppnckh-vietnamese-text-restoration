"""Personalized & Dialogue-Aware Vietnamese SLM Engine (ViTelex-SLM v2).

Combines:
1. Base SLM Predictor (`Sailor2-1B GGUF`, `ViSoBERT ONNX`, or fast `ViTelexNormalizer`)
2. Sliding Dialogue Context Window (extracts recent accented topics & proper names like 'Tú', 'cháo', 'đồ')
3. `UserStyleMemory` (applies contact-specific register, personal vocabulary, and instant post-edit rules)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .contextual_scorer import ViTelexNormalizer
from .keystroke_guardrail import (
    UNAMBIGUOUS_REVERSE_IME_MAP,
    apply_surgical_keystroke_guardrail,
    sentence_accent_ratio,
)
from .teencode_lexicon import PRESERVED_TEENCODE_TOKENS, PROTECTED_CODE_SWITCH_WORDS
from .telex_preprocessor import TelexKeystrokePreprocessor
from .user_style_memory import LearnedUpdate, UserStyleMemory
from .vietnamese_phonology import (
    HIGH_FREQ_SYLLABLES,
    is_valid_vietnamese_syllable,
    normalize_nfc,
    strip_all_diacritics,
)
from .word_splitter import VietnameseWordSplitter

_WORD_CLEAN_RE = re.compile(r"[A-Za-zÀ-ỹà-ỹĐđ]+", re.UNICODE)

# High-frequency neutral function words that should NOT trigger dialogue topic overrides
_DIALOGUE_STOPWORDS = {
    "có", "không", "là", "và", "của", "cho", "với", "trong", "này", "đó", "đây",
    "thì", "mà", "như", "nhưng", "đã", "đang", "sẽ", "rồi", "chưa", "cũng", "rất",
    "quá", "lắm", "một", "hai", "các", "những", "được", "bị", "phải", "đi", "về",
    "ra", "vào", "lên", "xuống", "làm", "xem", "coi", "sao", "gì", "nào", "ai",
    "tôi", "tao", "mình", "mày", "bạn", "anh", "chị", "em", "nó", "nha", "nhé", "ạ",
}


@dataclass
class PersonalizedResult:
    raw_input: str
    base_slm_output: str
    final_output: str
    contact_id: str
    dialogue_context_used: List[str]
    applied_notes: List[str] = field(default_factory=list)
    latency_ms: float = 0.0


def extract_dialogue_entities(dialogue_turns: Sequence[str], max_turns: int = 5) -> Dict[str, str]:
    """Extract salient accented words & proper names from recent conversation turns.

    Maps ASCII-stripped lowercase root -> most recent accented/cased form in the dialogue!
    Example:
        Turn: "Thằng Tú hôm nay nghỉ học ở trường hả?"
        Extracts: {'tu': 'Tú', 'nghi': 'nghỉ', 'hoc': 'học', 'truong': 'trường'}
        So when user replies "hoi tu xem sao", 'tu' grounds cleanly to 'Tú'!
    """
    entity_map: Dict[str, str] = {}
    recent = dialogue_turns[-max_turns:] if dialogue_turns else []

    for turn in recent:
        # Remove speaker prefix like "Bạn: " or "A: " if present
        body = turn.split(":", 1)[1].strip() if ":" in turn[:18] else turn
        words = _WORD_CLEAN_RE.findall(normalize_nfc(body))
        for idx, w in enumerate(words):
            low = w.lower()
            if low in _DIALOGUE_STOPWORDS or low in PRESERVED_TEENCODE_TOKENS or low in PROTECTED_CODE_SWITCH_WORDS:
                continue
            ascii_root = strip_all_diacritics(low)
            if len(ascii_root) < 2:
                continue

            # Case A: Mid-sentence Capitalized Proper Name (e.g. 'Tú', 'Khoa', 'Linh', 'Hùng') -> high value!
            if idx > 0 and w[0].isupper() and is_valid_vietnamese_syllable(low):
                entity_map[ascii_root] = w
            # Case B: Accented content word — ONLY store if `ascii_root` is NOT already a common valid
            # toneless Vietnamese word (prevents 'tại chỗ' from turning next turn's 'cho biết' into 'chỗ biết'!)
            elif (
                not w.isascii()
                and is_valid_vietnamese_syllable(low)
                and HIGH_FREQ_SYLLABLES.get(ascii_root, 0.0) < 8.4
            ):
                prev = entity_map.get(ascii_root)
                if prev is None or not prev[0].isupper():
                    entity_map[ascii_root] = low

    return entity_map


class PersonalizedDialogueSLM:
    """v2 Engine wrapping a Base SLM + Sliding Dialogue Context + Online UserStyleMemory."""

    def __init__(
        self,
        base_predict_fn: Optional[Callable[[str], str]] = None,
        style_memory: Optional[UserStyleMemory] = None,
        enable_dialogue_context: bool = True,
        enable_style_memory: bool = True,
        max_context_turns: int = 5,
    ) -> None:
        self.style_memory = style_memory or UserStyleMemory()
        self.word_splitter = VietnameseWordSplitter()
        self.telex_preprocessor = TelexKeystrokePreprocessor(lexicon=self.word_splitter.lexicon)
        self.enable_dialogue_context = enable_dialogue_context
        self.enable_style_memory = enable_style_memory
        self.max_context_turns = max_context_turns

        if base_predict_fn is None:
            fallback_norm = ViTelexNormalizer()
            self.base_predict_fn = lambda s: fallback_norm.normalize(s, mode="preserve").normalized
            self.is_neural_slm = False
        else:
            self.base_predict_fn = base_predict_fn
            self.is_neural_slm = True

        # Per-contact active conversation history buffer
        self.conversations: Dict[str, List[str]] = {}

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str | Path = Path("checkpoints/sailor2_1b_preserve_q4_k_m.gguf"),
        style_memory: Optional[UserStyleMemory] = None,
        n_gpu_layers: int = -1,
    ) -> "PersonalizedDialogueSLM":
        """Construct v2 engine backed directly by the trained Sailor2/Qwen GGUF model."""
        from llama_cpp import Llama

        llm = Llama(model_path=str(gguf_path), n_gpu_layers=n_gpu_layers, n_ctx=512, verbose=False)

        def _predict(text: str) -> str:
            out = llm(
                f"[SỬA] {text.strip()}\n[KQ] ",
                max_tokens=96,
                temperature=0.0,
                stop=["\n", "[SỬA]"],
                echo=False,
            )
            return out["choices"][0]["text"].strip()

        return cls(base_predict_fn=_predict, style_memory=style_memory)

    def add_partner_turn(self, contact_id: str, message: str) -> None:
        """Append an incoming partner message to the conversation context window."""
        turns = self.conversations.setdefault(contact_id, [])
        turns.append(f"Đối phương: {normalize_nfc(message.strip())}")
        if len(turns) > 20:
            del turns[:-20]

    def get_recent_turns(self, contact_id: str) -> List[str]:
        return list(self.conversations.get(contact_id, [])[-self.max_context_turns :])

    def suggest(
        self,
        raw_text: str,
        contact_id: str = "ban_than",
        external_context: Optional[Sequence[str]] = None,
    ) -> PersonalizedResult:
        """Produce a context-aware, user-style-personalized correction suggestion."""
        t0 = time.perf_counter()
        raw_clean = normalize_nfc(raw_text.strip())
        if not raw_clean:
            return PersonalizedResult("", "", "", contact_id, [])

        self.style_memory.ensure_contact(contact_id)
        turns = list(external_context) if external_context is not None else self.get_recent_turns(contact_id)
        turns_window = turns[-self.max_context_turns :]

        # Step 00: Fast Probabilistic Bilingual Language Identification (Viterbi HMM LID)
        # If the user is typing an English sentence/clause ('how does', 'what is this', etc.), leave it 100% untouched!
        lid = self.telex_preprocessor.lid
        if lid.is_predominantly_english(raw_clean) and not any(
            w.lower() in UNAMBIGUOUS_REVERSE_IME_MAP for w in raw_clean.split()
        ):
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return PersonalizedResult(
                raw_input=raw_clean,
                base_slm_output=raw_clean,
                final_output=raw_clean,
                contact_id=contact_id,
                dialogue_context_used=turns_window,
                applied_notes=["LID: Câu tiếng Anh (giữ nguyên 100%)"],
                latency_ms=round(dt_ms, 2),
            )

        # Step 0A: Pre-SLM Run-On Word Splitting ('nhuv' -> 'nhu v', 'truioi' -> 'troi oi', 'mafchuwri' -> 'maf chuwri')
        split_overrides = self.style_memory.split_overrides if self.enable_style_memory else None
        pre_split_text, splits_applied = self.word_splitter.split_sentence(
            raw_clean, user_split_overrides=split_overrides
        )

        # Step 0B: Spacebar Boundary Re-Alignment + Deterministic Telex & Transposition Recovery
        aligned_raw_text, space_notes = self.telex_preprocessor.realign_sentence_spaces(pre_split_text)
        pre_slm_text, telex_notes = self.telex_preprocessor.preprocess_sentence(aligned_raw_text)

        # Step 1: Base SLM restoration + Surgical Per-Token Keystroke & English-Island Guardrail
        slm_input = (
            self.telex_preprocessor.demote_suspect_unikey_modifiers(pre_slm_text)
            if self.is_neural_slm
            else pre_slm_text
        )
        en_tags = lid.tag_tokens(slm_input.split())
        en_mask = [tg == "EN" for tg in en_tags]
        raw_base_out = normalize_nfc(self.base_predict_fn(slm_input).strip())
        base_out, guard_notes = apply_surgical_keystroke_guardrail(
            raw_input=aligned_raw_text,
            pre_slm_text=slm_input,
            slm_pred=raw_base_out,
            extra_protected=set(self.style_memory.personal_entities.keys()),
            en_mask=en_mask,
        )

        # Step 2: Dialogue Entity & Topic Grounding (disabled when input already has >=50% diacritics / Active-IME!)
        active_ime = sentence_accent_ratio(aligned_raw_text.split()) >= 0.50
        dial_entities = (
            extract_dialogue_entities(turns_window, self.max_context_turns)
            if (self.enable_dialogue_context and not active_ime)
            else {}
        )

        # Step 3: UserStyleMemory & Dialogue Refinement
        applied_notes: List[str] = (
            [f"Tách từ dính chữ: '{orig_tok}' -> '{sp_tok}'" for orig_tok, sp_tok in splits_applied]
            + space_notes
            + telex_notes
            + guard_notes
        )
        if self.enable_style_memory or self.enable_dialogue_context:
            # Keep raw_words anchored to `aligned_raw_text` so shifted words ('al af' -> 'a laf') align cleanly!
            raw_words = aligned_raw_text.split()
            base_words = base_out.split()
            if self.enable_style_memory:
                refined_words, mem_notes = self.style_memory.apply_learned_overrides(
                    raw_words=raw_words,
                    current_words=base_words,
                    contact_id=contact_id,
                    dialogue_entities=dial_entities if self.enable_dialogue_context else None,
                )
                # Ensure UserStyleMemory never corrupts Viterbi-HMM English island tokens ('can', 'it', 'me', 'how'),
                # while still respecting explicitly learned personal entities / casing rules (e.g. 'slm' -> 'SLM').
                if len(refined_words) == len(en_mask):
                    slm_in_toks = slm_input.split()
                    for idx_m, is_en in enumerate(en_mask):
                        if is_en and idx_m < len(slm_in_toks):
                            raw_m_low = normalize_nfc(slm_in_toks[idx_m].lower())
                            learned_ent = self.style_memory.personal_entities.get(raw_m_low)
                            if learned_ent and refined_words[idx_m] == learned_ent:
                                continue
                            if refined_words[idx_m].lower() == raw_m_low and refined_words[idx_m] != slm_in_toks[idx_m]:
                                continue
                            if refined_words[idx_m] != slm_in_toks[idx_m]:
                                refined_words[idx_m] = slm_in_toks[idx_m]
                                if idx_m < len(raw_words):
                                    mem_notes = [n for n in mem_notes if f"'{raw_words[idx_m]}'" not in n]
                applied_notes.extend(mem_notes)
            else:
                # Ablation mode: Dialogue Context ONLY (no UserStyleMemory)
                refined_words = list(base_words)
                if len(raw_words) == len(refined_words):
                    for i, rw in enumerate(raw_words):
                        r_low = rw.lower()
                        if r_low in dial_entities and dial_entities[r_low] != refined_words[i]:
                            # Apply strong proper-noun or ambiguous-root grounding from dialogue
                            cand = dial_entities[r_low]
                            if cand[0].isupper() or strip_all_diacritics(refined_words[i]).lower() == r_low:
                                applied_notes.append(f"Ngữ cảnh hội thoại: '{rw}' -> '{cand}'")
                                refined_words[i] = cand
            final_out = " ".join(refined_words)
        else:
            final_out = base_out

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return PersonalizedResult(
            raw_input=raw_clean,
            base_slm_output=base_out,
            final_output=final_out,
            contact_id=contact_id,
            dialogue_context_used=turns_window,
            applied_notes=applied_notes,
            latency_ms=round(dt_ms, 2),
        )

    def commit_user_turn(
        self,
        raw_input: str,
        ai_suggestion: str,
        user_final_text: str,
        contact_id: str = "ban_than",
        external_context: Optional[Sequence[str]] = None,
        persist: bool = True,
    ) -> List[LearnedUpdate]:
        """Called when the user accepts OR edits AI's suggestion and sends the message.

        1. Immediately updates `UserStyleMemory` (Online Passive-Aggressive + Phrase/Style rules)
        2. Appends the sent message to the active conversation window
        3. Logs the turn into `continual_lora_buffer.jsonl` for Slow-Loop LoRA consolidation
        """
        turns = list(external_context) if external_context is not None else self.get_recent_turns(contact_id)
        # Pass pre-split input to learn_from_feedback when lengths align (e.g. 'truioi no quynh t' -> 5 words == 'trời ơi nó quýnh t')
        pre_split_text, _ = self.word_splitter.split_sentence(
            raw_input, user_split_overrides=self.style_memory.split_overrides
        )
        effective_raw = pre_split_text if len(pre_split_text.split()) == len(user_final_text.split()) else raw_input
        updates = self.style_memory.learn_from_feedback(
            raw_input=effective_raw,
            ai_output=ai_suggestion,
            user_final=user_final_text,
            contact_id=contact_id,
            dialogue_turns=turns,
            persist=persist,
        )
        conv = self.conversations.setdefault(contact_id, [])
        conv.append(f"Tôi: {normalize_nfc(user_final_text.strip())}")
        if len(conv) > 20:
            del conv[:-20]
        return updates

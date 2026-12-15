"""Persistent User Writing Style Memory & Instant Post-Edit Online Learner (ViTelex-SLM v2).

Implements the Fast Loop of our Complementary Learning Systems (CLS) architecture:
1. Remembers the user's writing style globally AND per conversation partner (`contact_id`),
   such as 'ban_than' (keeps 't', 'm', 'ko', 'nha'), 'giang_vien' (expands 'ko'->'không',
   'dc'->'được', respects polite particles 'ạ', 'dạ'), or custom contacts.
2. Learns IMMEDIATELY (< 1 ms) when the user edits the AI's suggested output (`y_ai -> y_user`)
   using Online Passive-Aggressive / Perceptron feature updates over:
     - Multi-word phrases (e.g. 'da banh' -> 'đá banh', 'do an' -> 'đồ án')
     - Contact-specific lexical/register choices (e.g. ('giang_vien', 'ko') -> 'không')
     - Contextual left/right bigrams (e.g. ('ăn', 'chao') -> 'cháo')
     - Personal entities & protected custom words (e.g. 'Tú', 'Khoa', 'Linh' with exact casing!)
3. Logs verified post-edit episodes into `continual_lora_buffer.jsonl` so the user can
   periodically consolidate personal style into LoRA weights (Notebook 03).
"""

from __future__ import annotations

import difflib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .vietnamese_phonology import normalize_nfc, strip_all_diacritics


@dataclass
class LearnedUpdate:
    rule_type: str      # 'phrase', 'contact_style', 'context_word', 'personal_entity', 'sentence_ending'
    source_span: str
    learned_target: str
    previous_ai: str
    contact_id: str
    description: str


class UserStyleMemory:
    """Persistent on-device personal style & online post-edit memory."""

    def __init__(
        self,
        storage_path: Path = Path("data/user_memory/user_style_memory.json"),
        replay_buffer_path: Path = Path("data/user_memory/continual_lora_buffer.jsonl"),
        learning_rate: float = 2.5,
        max_weight: float = 10.0,
        min_hard_rule_count: int = 2,
    ) -> None:
        self.storage_path = Path(storage_path)
        self.replay_buffer_path = Path(replay_buffer_path)
        self.lr = learning_rate
        self.max_weight = max_weight
        self.min_hard_rule_count = max(1, min_hard_rule_count)

        # 1. Exact 2-word & 3-word raw phrase -> user preferred phrase (global & per-contact)
        #    Key format: f"{contact_id}||{raw_phrase_lower}" or f"*||{raw_phrase_lower}"
        self.phrase_overrides: Dict[str, Dict[str, float]] = {}

        # 2. Contact-specific word/style preference: f"{contact_id}||{raw_low}" -> {target_word: weight}
        self.contact_word_weights: Dict[str, Dict[str, float]] = {}

        # 3. Global lexical preference: raw_low -> {target_word: weight}
        self.global_word_weights: Dict[str, Dict[str, float]] = {}

        # 4. Contextual bigram/trigram weights:
        #    left:  f"{prev_target_low}||{raw_low}" -> {target_word: weight}
        #    right: f"{prev_target_low}||{raw_low}||{next_raw_low}" -> {target_word: weight}
        self.left_ctx_weights: Dict[str, Dict[str, float]] = {}
        self.right_ctx_weights: Dict[str, Dict[str, float]] = {}

        # 5. Personal entities & custom words preserving exact casing (ascii_low -> ExactCaseWord)
        self.personal_entities: Dict[str, str] = {}

        # 6. Learned 1-to-N run-on word split overrides (e.g. 'nhuv' -> 'như v', 'truioi' -> 'trời ơi')
        self.split_overrides: Dict[str, str] = {}

        # 6b. Observation counts before promoting a contact style edit into a hard `teencode_expand` rule
        self.style_edit_counts: Dict[str, int] = {}

        # 7. Contact metadata & style statistics (e.g. formality hints, preferred ending particles)
        self.contact_profiles: Dict[str, Dict[str, object]] = {
            "ban_than": {
                "label": "Bạn thân (Casual / giữ teencode)",
                "teencode_expand": {},
                "interaction_count": 0,
                "edit_count": 0,
            },
            "giang_vien": {
                "label": "Giảng viên / Sếp (Lịch sự / chuẩn mực)",
                "teencode_expand": {"ko": "không", "k": "không", "dc": "được", "đc": "được"},
                "interaction_count": 0,
                "edit_count": 0,
            },
        }

        self.total_interactions = 0
        self.total_user_edits = 0
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _load(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            self.phrase_overrides = data.get("phrase_overrides", {})
            self.contact_word_weights = data.get("contact_word_weights", {})
            self.global_word_weights = data.get("global_word_weights", {})
            self.left_ctx_weights = data.get("left_ctx_weights", {})
            self.right_ctx_weights = data.get("right_ctx_weights", {})
            self.personal_entities = data.get("personal_entities", {})
            self.split_overrides = data.get("split_overrides", {})
            self.style_edit_counts = data.get("style_edit_counts", {})
            self.contact_profiles.update(data.get("contact_profiles", {}))
            self.total_interactions = int(data.get("total_interactions", 0))
            self.total_user_edits = int(data.get("total_user_edits", 0))
        except Exception:
            pass

    def save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "phrase_overrides": self.phrase_overrides,
            "contact_word_weights": self.contact_word_weights,
            "global_word_weights": self.global_word_weights,
            "left_ctx_weights": self.left_ctx_weights,
            "right_ctx_weights": self.right_ctx_weights,
            "personal_entities": self.personal_entities,
            "split_overrides": self.split_overrides,
            "style_edit_counts": self.style_edit_counts,
            "contact_profiles": self.contact_profiles,
            "total_interactions": self.total_interactions,
            "total_user_edits": self.total_user_edits,
        }
        tmp = self.storage_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.storage_path)

    def ensure_contact(self, contact_id: str, label: Optional[str] = None) -> None:
        if contact_id not in self.contact_profiles:
            self.contact_profiles[contact_id] = {
                "label": label or contact_id,
                "teencode_expand": {},
                "interaction_count": 0,
                "edit_count": 0,
            }

    def _bump(self, table: Dict[str, Dict[str, float]], key: str, target: str, delta: float) -> None:
        bucket = table.setdefault(key, {})
        updated = bucket.get(target, 0.0) + delta
        # Clip online weights to prevent single repeated patterns from overwhelming the base SLM
        clamped = max(-self.max_weight, min(self.max_weight, updated))
        bucket[target] = round(clamped, 4)

    def _record_hard_style_rule(
        self, contact_id: str, prof: Dict[str, object], raw_low: str, target: str
    ) -> bool:
        """Promote a style rewrite into hard `teencode_expand` only after repeated consistent edits."""
        key = f"{contact_id}||{raw_low}||{target}"
        count = int(self.style_edit_counts.get(key, 0)) + 1
        self.style_edit_counts[key] = count
        if count >= self.min_hard_rule_count:
            tc_map = prof.setdefault("teencode_expand", {})
            if isinstance(tc_map, dict):
                tc_map[raw_low] = target
            return True
        return False

    # ------------------------------------------------------------------
    # Scoring & Inference Application
    # ------------------------------------------------------------------
    def score_word_choice(
        self,
        raw_word: str,
        candidate_word: str,
        contact_id: str = "ban_than",
        prev_word: str = "",
        next_raw_word: str = "",
    ) -> float:
        """Compute personal style & online-learned log-score bonus for `candidate_word`."""
        raw_low = normalize_nfc(raw_word.lower())
        cand_norm = normalize_nfc(candidate_word)
        cand_low = cand_norm.lower()

        score = 0.0
        # 1. Contact-specific style rule (strongest personal register signal!)
        prof = self.contact_profiles.get(contact_id, {})
        tc_map = prof.get("teencode_expand", {})
        if isinstance(tc_map, dict) and raw_low in tc_map:
            if cand_low == tc_map[raw_low].lower():
                score += 4.5
            elif cand_low == raw_low and tc_map[raw_low].lower() != raw_low:
                score -= 3.0

        is_style_or_case = (
            strip_all_diacritics(cand_norm).lower() != strip_all_diacritics(raw_low)
            or (any(c.isupper() for c in cand_norm) and not any(c.isupper() for c in raw_word))
        )
        c_key = f"{contact_id}||{raw_low}"
        # Allow soft contact-level anti-overcorrection (keeping raw_low) without hard-locking homographs
        c_mult = 1.25 if is_style_or_case else (0.65 if cand_low == raw_low else 0.0)
        score += self.contact_word_weights.get(c_key, {}).get(cand_norm, 0.0) * c_mult

        # 2. Contextual bigram/trigram weights (prev word including <BOS> + next raw word)
        if prev_word:
            l_key = f"{normalize_nfc(prev_word.lower())}||{raw_low}"
            score += self.left_ctx_weights.get(l_key, {}).get(cand_norm, 0.0) * 1.25
        if prev_word and next_raw_word:
            tri_key = f"{normalize_nfc(prev_word.lower())}||{raw_low}||{normalize_nfc(next_raw_word.lower())}"
            score += self.right_ctx_weights.get(tri_key, {}).get(cand_norm, 0.0) * 1.35

        # 3. Global personal lexical preference (active for shorthand/style/casing, never blind homographs)
        g_mult = 0.85 if is_style_or_case else 0.0
        score += self.global_word_weights.get(raw_low, {}).get(cand_norm, 0.0) * g_mult

        # 4. Personal proper name / entity dictionary
        ent = self.personal_entities.get(raw_low)
        if ent and cand_norm == ent:
            score += 3.2

        return score

    def apply_learned_overrides(
        self,
        raw_words: Sequence[str],
        current_words: Sequence[str],
        contact_id: str = "ban_than",
        dialogue_entities: Optional[Dict[str, str]] = None,
    ) -> Tuple[List[str], List[str]]:
        """Refine a word-aligned prediction using Dialogue Entities + UserStyleMemory.

        Safe by design: operates strictly on aligned spans of `raw_words` so it NEVER
        hallucinates extra unrelated words!
        Returns `(refined_words, list_of_applied_explanations)`.
        """
        if len(raw_words) != len(current_words):
            # Even if length differs (e.g. 'ntn' -> 'như thế nào'), still apply contact register rules safely
            return self._apply_nonaligned_style(raw_words, current_words, contact_id, dialogue_entities)

        out = list(current_words)
        notes: List[str] = []
        n = len(raw_words)
        consumed = [False] * n

        # Pass 1: Learned Multi-Word Phrase Overrides (3-grams then 2-grams, e.g. 'da banh' -> 'đá banh')
        for span_len in (3, 2):
            i = 0
            while i <= n - span_len:
                if any(consumed[i : i + span_len]):
                    i += 1
                    continue
                raw_span = " ".join(normalize_nfc(w.lower()) for w in raw_words[i : i + span_len])
                best_phrase = None
                best_w = 1.2  # Minimum threshold to trigger override

                for key in (f"{contact_id}||{raw_span}", f"*||{raw_span}"):
                    for cand_phrase, w in self.phrase_overrides.get(key, {}).items():
                        if w > best_w and len(cand_phrase.split()) == span_len:
                            best_w = w
                            best_phrase = cand_phrase

                if best_phrase is not None:
                    new_parts = best_phrase.split()
                    if out[i : i + span_len] != new_parts:
                        notes.append(f"Memory cụm từ: '{raw_span}' -> '{best_phrase}' (w={best_w:.1f})")
                        out[i : i + span_len] = new_parts
                    for k in range(i, i + span_len):
                        consumed[k] = True
                    i += span_len
                else:
                    i += 1

        # Pass 2: Token-level Dialogue Entities + Contact Register + Learned Word Preferences
        prof = self.contact_profiles.get(contact_id, {})
        tc_map = prof.get("teencode_expand", {}) if isinstance(prof.get("teencode_expand"), dict) else {}

        for i in range(n):
            if consumed[i]:
                continue
            raw_w = raw_words[i]
            raw_low = normalize_nfc(raw_w.lower())
            curr_w = out[i]
            prev_w = out[i - 1] if i > 0 else "<BOS>"
            next_raw = raw_words[i + 1] if i + 1 < n else "<EOS>"

            # 2a. Contact-specific shorthand/teencode policy (e.g. 'ko' -> 'không' for giang_vien)
            if raw_low in tc_map:
                preferred = tc_map[raw_low]
                if curr_w.lower() != preferred.lower():
                    out[i] = preferred
                    notes.append(f"Văn phong [{contact_id}]: '{raw_w}' -> '{preferred}'")
                    continue

            # 2b. Check candidate pool from learned weights & dialogue entities
            cand_pool = {curr_w}
            for tbl, key in (
                (self.contact_word_weights, f"{contact_id}||{raw_low}"),
                (self.global_word_weights, raw_low),
                (self.left_ctx_weights, f"{normalize_nfc(prev_w.lower())}||{raw_low}" if prev_w else ""),
                (
                    self.right_ctx_weights,
                    f"{normalize_nfc(prev_w.lower())}||{raw_low}||{normalize_nfc(next_raw.lower())}"
                    if (prev_w and next_raw)
                    else "",
                ),
            ):
                if key and key in tbl:
                    cand_pool.update(tbl[key].keys())

            if raw_low in self.personal_entities:
                cand_pool.add(self.personal_entities[raw_low])

            if dialogue_entities and raw_low in dialogue_entities:
                cand_pool.add(dialogue_entities[raw_low])

            if len(cand_pool) <= 1:
                continue

            best_cand = curr_w
            # Give current base SLM output a small default stability margin (1.5)
            best_sc = self.score_word_choice(raw_w, curr_w, contact_id, prev_w, next_raw) + 1.5

            for cand in cand_pool:
                # Safety check: candidate must share stripped ASCII root OR be a learned style mapping for raw_low
                same_root = strip_all_diacritics(cand).lower() == strip_all_diacritics(raw_w).lower()
                explicitly_learned = (
                    cand in self.contact_word_weights.get(f"{contact_id}||{raw_low}", {})
                    or cand in self.global_word_weights.get(raw_low, {})
                )
                if not (same_root or explicitly_learned):
                    continue

                sc = self.score_word_choice(raw_w, cand, contact_id, prev_w, next_raw)
                # Dialogue entity grounding boost (e.g. 'Tú' mentioned 1 turn ago!)
                if dialogue_entities and dialogue_entities.get(raw_low) == cand:
                    # Extra boost if capitalized proper noun in dialogue (strong entity signal!)
                    sc += 3.6 if cand[0].isupper() else 2.2

                if sc > best_sc:
                    best_sc = sc
                    best_cand = cand

            if best_cand != curr_w:
                src_tag = (
                    "Ngữ cảnh hội thoại"
                    if (dialogue_entities and dialogue_entities.get(raw_low) == best_cand)
                    else f"Memory cá nhân [{contact_id}]"
                )
                notes.append(f"{src_tag}: '{raw_w}' ('{curr_w}' -> '{best_cand}')")
                out[i] = best_cand

        return out, notes

    def _apply_nonaligned_style(
        self,
        raw_words: Sequence[str],
        current_words: Sequence[str],
        contact_id: str,
        dialogue_entities: Optional[Dict[str, str]],
    ) -> Tuple[List[str], List[str]]:
        prof = self.contact_profiles.get(contact_id, {})
        tc_map = prof.get("teencode_expand", {}) if isinstance(prof.get("teencode_expand"), dict) else {}
        out = list(current_words)
        notes: List[str] = []
        for i, w in enumerate(out):
            low = normalize_nfc(w.lower())
            if low in tc_map and tc_map[low] != w:
                notes.append(f"Văn phong [{contact_id}]: '{w}' -> '{tc_map[low]}'")
                out[i] = tc_map[low]
            elif dialogue_entities and low in dialogue_entities and dialogue_entities[low][0].isupper():
                notes.append(f"Ngữ cảnh hội thoại: '{w}' -> '{dialogue_entities[low]}'")
                out[i] = dialogue_entities[low]
        return out, notes

    # ------------------------------------------------------------------
    # Interactive Post-Edit Online Learning (Fast + Slow Loops!)
    # ------------------------------------------------------------------
    def learn_from_feedback(
        self,
        raw_input: str,
        ai_output: str,
        user_final: str,
        contact_id: str = "ban_than",
        dialogue_turns: Optional[Sequence[str]] = None,
        persist: bool = True,
    ) -> List[LearnedUpdate]:
        """Learn IMMEDIATELY from the user's acceptance or post-edit of AI's correction!

        Aligns `(raw_input, ai_output, user_final)` and performs Online Passive-Aggressive
        updates on lexical, contextual, contact-register, and multi-word phrase weights.
        Also records the verified episode into `continual_lora_buffer.jsonl`.
        """
        self.ensure_contact(contact_id)
        raw_norm = normalize_nfc(raw_input.strip())
        ai_norm = normalize_nfc(ai_output.strip())
        user_norm = normalize_nfc(user_final.strip())

        self.total_interactions += 1
        prof = self.contact_profiles[contact_id]
        prof["interaction_count"] = int(prof.get("interaction_count", 0)) + 1

        was_edited = ai_norm != user_norm
        if was_edited:
            self.total_user_edits += 1
            prof["edit_count"] = int(prof.get("edit_count", 0)) + 1

        updates: List[LearnedUpdate] = []
        raw_words = raw_norm.split()
        ai_words = ai_norm.split()
        user_words = user_norm.split()

        # Case 1: Clean 1-to-1 word alignment across raw, ai, and user (most common in Vietnamese!)
        if len(raw_words) == len(user_words):
            ai_aligned = ai_words if len(ai_words) == len(user_words) else raw_words
            changed_positions = [i for i in range(len(user_words)) if ai_aligned[i] != user_words[i]]

            for i in changed_positions:
                rw_low = raw_words[i].lower()
                aw = ai_aligned[i]
                uw = user_words[i]
                prev_u = user_words[i - 1] if i > 0 else "<BOS>"
                next_r = raw_words[i + 1].lower() if i + 1 < len(raw_words) else "<EOS>"

                # Online Perceptron: Reward user choice (+lr), Penalize wrong AI choice (-lr)
                self._bump(self.contact_word_weights, f"{contact_id}||{rw_low}", uw, +self.lr)
                self._bump(self.contact_word_weights, f"{contact_id}||{rw_low}", aw, -self.lr * 0.8)

                self._bump(self.global_word_weights, rw_low, uw, +self.lr * 0.8)
                self._bump(self.global_word_weights, rw_low, aw, -self.lr * 0.6)

                if prev_u:
                    self._bump(self.left_ctx_weights, f"{prev_u.lower()}||{rw_low}", uw, +self.lr)
                    self._bump(self.left_ctx_weights, f"{prev_u.lower()}||{rw_low}", aw, -self.lr * 0.8)
                if prev_u and next_r:
                    tri_k = f"{prev_u.lower()}||{rw_low}||{next_r}"
                    self._bump(self.right_ctx_weights, tri_k, uw, +self.lr)
                    self._bump(self.right_ctx_weights, tri_k, aw, -self.lr * 0.8)

                # Detect Personal Proper Noun (e.g. user capitalized 'Tú', 'Khoa', 'Linh' mid-sentence!)
                if i > 0 and uw[0].isupper() and strip_all_diacritics(uw).lower() == strip_all_diacritics(rw_low):
                    self.personal_entities[rw_low] = uw
                    updates.append(
                        LearnedUpdate(
                            "personal_entity",
                            raw_words[i],
                            uw,
                            aw,
                            contact_id,
                            f"Đã nhớ tên riêng cá nhân: '{raw_words[i]}' -> '{uw}'",
                        )
                    )
                # Detect Contact Register / Teencode Style Preference (e.g. 'ko' -> 'không' or 'không' -> 'ko')
                elif strip_all_diacritics(uw).lower() != strip_all_diacritics(rw_low):
                    self._record_hard_style_rule(contact_id, prof, rw_low, uw)
                    updates.append(
                        LearnedUpdate(
                            "contact_style",
                            raw_words[i],
                            uw,
                            aw,
                            contact_id,
                            f"Đã học văn phong [{contact_id}]: '{raw_words[i]}' -> '{uw}'",
                        )
                    )
                else:
                    # If user reverted AI's teencode expansion back to raw teencode (e.g. 'không' -> 'ko')
                    if rw_low == uw.lower() and aw.lower() != uw.lower():
                        self._record_hard_style_rule(contact_id, prof, rw_low, uw)
                    updates.append(
                        LearnedUpdate(
                            "context_word",
                            raw_words[i],
                            uw,
                            aw,
                            contact_id,
                            f"Đã học ngữ cảnh: '{raw_words[i]}' -> '{uw}' (thay vì '{aw}')",
                        )
                    )

            # Learn 2-word compound phrases around edited positions (e.g. 'da banh' -> 'đá banh'!)
            learned_spans = set()
            for i in changed_positions:
                for start in (i - 1, i):
                    if 0 <= start and start + 2 <= len(user_words) and start not in learned_spans:
                        # Learn 2-gram if both words belong to a meaningful phrase or both were edited
                        raw_bg = f"{raw_words[start].lower()} {raw_words[start + 1].lower()}"
                        usr_bg = f"{user_words[start]} {user_words[start + 1]}"
                        ai_bg = f"{ai_aligned[start]} {ai_aligned[start + 1]}"
                        if usr_bg != ai_bg:
                            self._bump(self.phrase_overrides, f"{contact_id}||{raw_bg}", usr_bg, +self.lr)
                            self._bump(self.phrase_overrides, f"*||{raw_bg}", usr_bg, +self.lr * 0.85)
                            self._bump(self.phrase_overrides, f"*||{raw_bg}", ai_bg, -self.lr * 0.7)
                            learned_spans.add(start)
                            if (start + 1) in changed_positions and start in changed_positions:
                                updates.append(
                                    LearnedUpdate(
                                        "phrase",
                                        raw_bg,
                                        usr_bg,
                                        ai_bg,
                                        contact_id,
                                        f"Đã học cụm từ: '{raw_bg}' -> '{usr_bg}'",
                                    )
                                )
        elif was_edited:
            # Case 2: Length changed (e.g. user split a run-on word 'nhuv' -> 'như v', or added 'ạ' at end!)
            # CRITICAL: If len(raw_words) == len(ai_words), align `ai_words` vs `user_words` FIRST so we
            # ONLY extract spans where the user actually disagreed with AI (never touching already-correct words like 'maf chuwri'!).
            if len(raw_words) == len(ai_words):
                matcher = difflib.SequenceMatcher(a=ai_words, b=user_words, autojunk=False)
                for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                    if tag == "replace" and (i2 - i1) >= 1 and (j2 - j1) >= 1:
                        r_span = " ".join(w.lower() for w in raw_words[i1:i2])
                        u_span = " ".join(user_words[j1:j2])
                        a_span = " ".join(ai_words[i1:i2])
                        if (i2 - i1) == 1 and (j2 - j1) >= 2:
                            # User split a single run-on word into multiple words!
                            self.split_overrides[r_span] = u_span
                            updates.append(
                                LearnedUpdate(
                                    "runon_split",
                                    r_span,
                                    u_span,
                                    a_span,
                                    contact_id,
                                    f"Đã học tách từ dính chữ: '{r_span}' -> '{u_span}'",
                                )
                            )
                        else:
                            # Only promote to hard `teencode_expand` after repeated consistent shorthand/style rewrites
                            if (i2 - i1) == 1 and strip_all_diacritics(u_span).lower() != strip_all_diacritics(r_span).lower():
                                self._record_hard_style_rule(contact_id, prof, r_span, u_span)
                            updates.append(
                                LearnedUpdate(
                                    "contact_style",
                                    r_span,
                                    u_span,
                                    a_span,
                                    contact_id,
                                    f"Đã học cách diễn đạt [{contact_id}]: '{r_span}' -> '{u_span}'",
                                )
                            )
                    elif tag == "insert" and j2 == len(user_words):
                        ending = " ".join(user_words[j1:j2])
                        ending_counts = prof.setdefault("preferred_endings", {})
                        if isinstance(ending_counts, dict):
                            ending_counts[ending] = int(ending_counts.get(ending, 0)) + 1
                        updates.append(
                            LearnedUpdate(
                                "sentence_ending",
                                "<cuối câu>",
                                ending,
                                "",
                                contact_id,
                                f"Ghi nhận thói quen thêm '{ending}' cuối câu khi nhắn [{contact_id}]",
                            )
                        )
            else:
                matcher = difflib.SequenceMatcher(a=raw_words, b=user_words, autojunk=False)
                for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                    if tag == "replace" and (i2 - i1) == 1 and (j2 - j1) >= 2:
                        r_span = raw_words[i1].lower()
                        u_span = " ".join(user_words[j1:j2])
                        self.split_overrides[r_span] = u_span
                        updates.append(
                            LearnedUpdate(
                                "runon_split",
                                r_span,
                                u_span,
                                ai_norm,
                                contact_id,
                                f"Đã học tách từ dính chữ: '{r_span}' -> '{u_span}'",
                            )
                        )

        # Slow Loop: Append verified example to Continual LoRA Replay Buffer!
        self._append_replay_buffer(raw_norm, ai_norm, user_norm, contact_id, dialogue_turns, was_edited)
        if persist:
            self.save()
        return updates

    def _append_replay_buffer(
        self,
        raw_input: str,
        ai_output: str,
        user_final: str,
        contact_id: str,
        dialogue_turns: Optional[Sequence[str]],
        was_edited: bool,
    ) -> None:
        self.replay_buffer_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": round(time.time(), 2),
            "contact_id": contact_id,
            "dialogue_context": list(dialogue_turns[-5:]) if dialogue_turns else [],
            "input": raw_input,
            "ai_initial": ai_output,
            "target": user_final,
            "was_edited": was_edited,
        }
        with self.replay_buffer_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def summary_dict(self, contact_id: Optional[str] = None) -> Dict[str, object]:
        """Return a concise summary of learned user style rules for UI/CLI inspection."""
        top_phrases = {}
        for k, bucket in self.phrase_overrides.items():
            if k.startswith("*||") and bucket:
                best_t, best_w = max(bucket.items(), key=lambda kv: kv[1])
                if best_w > 0:
                    top_phrases[k[3:]] = f"{best_t} (w={best_w:.1f})"

        contact_info = self.contact_profiles.get(contact_id, {}) if contact_id else self.contact_profiles
        return {
            "total_interactions": self.total_interactions,
            "total_user_edits": self.total_user_edits,
            "personal_entities": dict(self.personal_entities),
            "split_overrides": dict(self.split_overrides),
            "learned_phrases": top_phrases,
            "contact_profile": contact_info,
        }

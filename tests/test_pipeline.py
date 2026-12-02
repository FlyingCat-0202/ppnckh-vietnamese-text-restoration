"""Automated Unit Tests for ViTelex-SLM Core Components."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tempfile

from src.bamibert_model import KEEP_ID, SyllableVocab
from src.candidate_generator import VietnameseCandidateGenerator
from src.contextual_scorer import ViTelexNormalizer
from src.evaluate import compute_metrics
from src.personalized_normalizer import PersonalizedDialogueSLM
from src.qwerty_noise import qwerty_distance, weighted_telex_distance
from src.synthetic_dataset import make_teencode_preserving_pair
from src.telex_engine import compose_telex, decompose_to_telex
from src.telex_preprocessor import TelexKeystrokePreprocessor
from src.user_style_memory import UserStyleMemory
from src.vietnamese_phonology import is_valid_vietnamese_syllable
from src.word_splitter import VietnameseWordSplitter


class TestVietnamesePhonologyAndTelex(unittest.TestCase):
    def test_valid_and_invalid_syllables(self) -> None:
        for ok in ("bò", "được", "tiếng", "việt", "người", "phở", "học", "nghiêng", "gì"):
            self.assertTrue(is_valid_vietnamese_syllable(ok), f"Expected valid: {ok}")
        for bad in ("bod", "hcoj", "dduowck", "tieengd", "phor", "nguwfoi", "ko", "ntn"):
            self.assertFalse(is_valid_vietnamese_syllable(bad), f"Expected invalid: {bad}")

    def test_forward_and_reverse_telex(self) -> None:
        self.assertEqual(compose_telex("bof"), "bò")
        self.assertEqual(compose_telex("dduowcj"), "được")
        self.assertEqual(compose_telex("tieengs"), "tiếng")
        self.assertEqual(compose_telex("hocj"), "học")
        self.assertEqual(compose_telex("phowr"), "phở")
        self.assertEqual(compose_telex("nguwowif"), "người")

        self.assertIn("bof", decompose_to_telex("bò"))
        self.assertIn("dduowcj", decompose_to_telex("được"))
        self.assertIn("tieengs", decompose_to_telex("tiếng"))
        self.assertIn("hocj", decompose_to_telex("học"))
        self.assertIn("phowr", decompose_to_telex("phở"))

    def test_qwerty_proximity_for_bod_and_bof(self) -> None:
        # 'd' and 'f' are direct horizontal neighbors (distance == 1.0)
        self.assertAlmostEqual(qwerty_distance("d", "f"), 1.0, places=2)
        # Distance(bod, bof) must be strictly smaller than Distance(bod, boj) ('d' far from 'j')
        self.assertLess(weighted_telex_distance("bod", "bof"), weighted_telex_distance("bod", "boj"))


class TestCandidateGenerationAndPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gen = VietnameseCandidateGenerator()
        cls.norm = ViTelexNormalizer(candidate_generator=cls.gen)

    def test_telex_qwerty_candidate_bod_generates_bo(self) -> None:
        cands = self.gen.generate("bod", mode="formal")
        cand_texts = [c.text for c in cands[:5]]
        self.assertIn("bò", cand_texts, f"'bò' missing in top-5 candidates for 'bod': {cand_texts}")

    def test_telex_candidates_hard_cases(self) -> None:
        cases = {
            "dduowck": "được",
            "tieengd": "tiếng",
            "hcoj": "học",
            "phor": "phở",
            "nguwfoi": "người",
        }
        for noisy, expected in cases.items():
            cands = [c.text for c in self.gen.generate(noisy, mode="formal")[:6]]
            self.assertIn(expected, cands, f"Expected '{expected}' for '{noisy}', got {cands}")

    def test_contextual_normalization_telex_and_teencode(self) -> None:
        self.assertEqual(
            self.norm.normalize("hôm nay đi ăn phở bod không", mode="formal").normalized,
            "hôm nay đi ăn phở bò không",
        )
        self.assertEqual(
            self.norm.normalize("tôi ăn phor bod với bạn", mode="formal").normalized,
            "tôi ăn phở bò với bạn",
        )
        self.assertEqual(
            self.norm.normalize("câu này sửa dduowck không bạn", mode="formal").normalized,
            "câu này sửa được không bạn",
        )
        self.assertEqual(
            self.norm.normalize("mô hình chuẩn hóa tieengd việt", mode="formal").normalized,
            "mô hình chuẩn hóa tiếng việt",
        )

    def test_ambiguous_teencode_bt_and_hok(self) -> None:
        self.assertEqual(
            self.norm.normalize("t ko bt làm bài này ntn", mode="formal").normalized,
            "tôi không biết làm bài này như thế nào",
        )
        self.assertEqual(
            self.norm.normalize("hôm nay mình thấy bt thôi", mode="formal").normalized,
            "hôm nay mình thấy bình thường thôi",
        )
        self.assertEqual(
            self.norm.normalize("m làm xong bt chưa", mode="formal").normalized,
            "mày làm xong bài tập chưa",
        )
        self.assertEqual(
            self.norm.normalize("tối nay có đi ăn hok", mode="formal").normalized,
            "tối nay có đi ăn không",
        )
        self.assertEqual(
            self.norm.normalize("mình đang đi hok nhóm ở trường", mode="formal").normalized,
            "mình đang đi học nhóm ở trường",
        )

    def test_casual_vs_formal_mode_and_code_switching_protection(self) -> None:
        sent = "tối nay t push code xong rồi review PR nha"
        casual = self.norm.normalize(sent, mode="casual").normalized
        formal = self.norm.normalize(sent, mode="formal").normalized
        self.assertEqual(casual, "tối nay t push code xong rồi review PR nha")
        self.assertEqual(formal, "tối nay tôi push code xong rồi review PR nha")

    def test_preserve_teencode_default_mode(self) -> None:
        # User's exact real-world test cases: teencode MUST stay intact!
        self.assertEqual(self.norm.normalize("toi di gap ban").normalized, "tôi đi gặp bạn")
        self.assertEqual(self.norm.normalize("t muon do xe").normalized, "t muốn đỗ xe")
        self.assertEqual(self.norm.normalize("m co bi ngu ko").normalized, "m có bị ngu ko")
        self.assertEqual(self.norm.normalize("t ăn phor bod vs mn").normalized, "t ăn phở bò vs mn")
        self.assertEqual(self.norm.normalize("hnay t ko dc zui lắm mn").normalized, "hnay t ko dc zui lắm mn")

    def test_synthetic_teencode_preserving_alignment(self) -> None:
        import random

        rng = random.Random(123)
        for sent in (
            "tao muốn đỗ xe ở trước cổng trường",
            "mày có bị ngu không mà làm vậy",
            "hôm nay mình đi ăn phở bò với mọi người",
        ):
            inp, tgt, _mode = make_teencode_preserving_pair(sent, rng)
            self.assertEqual(len(inp.split()), len(tgt.split()), f"Misaligned pair: {inp} vs {tgt}")

    def test_syllable_vocab_basics(self) -> None:
        vocab = SyllableVocab()
        self.assertEqual(vocab.get_id("<KEEP>"), KEEP_ID)
        self.assertGreater(vocab.get_id("đỗ"), 0)
        self.assertGreater(vocab.get_id("ngu"), 0)
        self.assertGreater(vocab.get_id("ngủ"), 0)
        self.assertGreater(vocab.get_id("bò"), 0)

    def test_evaluation_metrics_sanity(self) -> None:
        s = compute_metrics(
            inputs=["ăn phở bod không", "trời mưa to"],
            targets=["ăn phở bò không", "trời mưa to"],
            predictions=["ăn phở bò không", "trời mưa to"],
            latencies_ms=[1.2, 0.8],
        )
        self.assertAlmostEqual(s.f05, 1.0)
        self.assertAlmostEqual(s.over_correction_rate, 0.0)


    def test_v2_dialogue_context_and_online_post_edit_learning(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = UserStyleMemory(
                storage_path=Path(tmpdir) / "style.json",
                replay_buffer_path=Path(tmpdir) / "replay.jsonl",
            )
            # Simulate base SLM making the exact empirical mistakes observed on v1
            stub_outputs = {
                "hoi tu xem sao": "hỏi tự xem sao",
                "em nop bao cao ko kip thay oi": "em nộp báo cáo ko kịp thầy ơi",
                "mai di da banh ko m": "mai đi đã bảnh ko m",
                "chieu di da banh san cu m": "chiều đi đã bảnh sân cũ m",
            }
            engine = PersonalizedDialogueSLM(
                base_predict_fn=lambda s: stub_outputs.get(s, s),
                style_memory=mem,
            )

            # 1. Dialogue Context Grounding ('tu' -> 'Tú' from previous partner message)
            engine.add_partner_turn("ban_than", "Thằng Tú hôm nay nghỉ học ở trường hả?")
            r1 = engine.suggest("hoi tu xem sao", contact_id="ban_than")
            self.assertEqual(r1.final_output, "hỏi Tú xem sao")

            # 2. Contact-Specific Style Register ('ko' -> 'không' for giang_vien, kept for ban_than)
            r2 = engine.suggest("em nop bao cao ko kip thay oi", contact_id="giang_vien")
            self.assertEqual(r2.final_output, "em nộp báo cáo không kịp thầy ơi")

            # 3. Online Post-Edit Learning: Turn A user edits 'đã bảnh' -> 'đá banh'
            r3_before = engine.suggest("mai di da banh ko m", contact_id="ban_than")
            self.assertEqual(r3_before.final_output, "mai đi đã bảnh ko m")
            updates = engine.commit_user_turn(
                raw_input="mai di da banh ko m",
                ai_suggestion=r3_before.final_output,
                user_final_text="mai đi đá banh ko m",
                contact_id="ban_than",
            )
            self.assertTrue(len(updates) > 0)

            # Turn B (immediately next message!): AI now automatically predicts 'đá banh'!
            r3_after = engine.suggest("chieu di da banh san cu m", contact_id="ban_than")
            self.assertEqual(r3_after.final_output, "chiều đi đá banh sân cũ m")
            # Replay buffer persisted for Continual LoRA
            self.assertTrue((Path(tmpdir) / "replay.jsonl").exists())

    def test_runon_word_splitter_and_anti_oversplit_guards(self) -> None:
        splitter = VietnameseWordSplitter()

        # 1. Must split real Vietnamese run-on / merged tokens
        self.assertEqual(splitter.split_token("nhuv"), ["nhu", "v"])
        self.assertEqual(splitter.split_token("truioi"), ["troi", "oi"])
        self.assertEqual(splitter.split_token("mafchuwri"), ["maf", "chuwri"])
        self.assertEqual(splitter.split_token("tieengsvieetj"), ["tieengs", "vieetj"])
        self.assertEqual(splitter.split_token("saoko"), ["sao", "ko"])
        self.assertEqual(splitter.split_token("muondoxe"), ["muon", "do", "xe"])
        self.assertEqual(splitter.split_token("khongbiet"), ["khong", "biet"])

        # 2. Must NEVER falsely split valid single syllables, single Telex typos, or English loanwords!
        for safe_tok in (
            "nguoi", "muon", "buon", "truong", "nghieng",
            "chuwri", "nghix", "maf", "bod", "dduowck", "phor", "hcoj",
            "camera", "video", "laptop", "messenger", "telegram", "review",
        ):
            self.assertEqual(splitter.split_token(safe_tok), [safe_tok], f"Falsely split: {safe_tok}")

        # 3. Variable-length edit diff must ONLY learn the changed run-on token, NOT untouched words
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = UserStyleMemory(
                storage_path=Path(tmpdir) / "style.json",
                replay_buffer_path=Path(tmpdir) / "replay.jsonl",
            )
            updates = mem.learn_from_feedback(
                raw_input="nghix sao maf chuwri t nhuv",
                ai_output="nghĩ sao mà chửi t nhứ",
                user_final="nghĩ sao mà chửi t như v",
                contact_id="ban_than",
            )
            self.assertEqual(len(updates), 1)
            self.assertEqual(updates[0].source_span, "nhuv")
            self.assertEqual(mem.split_overrides.get("nhuv"), "như v")

    def test_telex_keystroke_preprocessor(self) -> None:
        pre = TelexKeystrokePreprocessor()
        # Deferred & transposed Telex
        self.assertEqual(pre.preprocess_token("daaud")[0], "đâu")
        self.assertEqual(pre.preprocess_token("ngihx")[0], "nghĩ")
        self.assertEqual(pre.preprocess_token("thsuw")[0], "thứ")
        self.assertEqual(pre.preprocess_token("casi")[0], "cái")
        # Plain adjacent swap colliding with English 'trio' -> un-swaps to 'troi' for SLM context
        self.assertEqual(pre.preprocess_token("trio")[0], "troi")
        # Must NOT prematurely lock 'bod' or 'phor' (left for SLM context!)
        self.assertEqual(pre.preprocess_token("bod")[0], "bod")
        self.assertEqual(pre.preprocess_token("phor")[0], "phor")

    def test_missing_character_truncated_syllable_recovery(self) -> None:
        pre = TelexKeystrokePreprocessor()
        # User's exact cases: 'liệ' & 'lieej' -> 'liệu' (and context-sensitive 'tê liệ' -> 'tê liệt'!)
        self.assertEqual(pre.preprocess_sentence("liệ có làm được ko")[0], "liệu có làm được ko")
        self.assertEqual(pre.preprocess_sentence("tài lieej nghiên cứu")[0], "tài liệu nghiên cứu")
        self.assertEqual(pre.preprocess_sentence("bị tê liệ cả tay")[0], "bị tê liệt cả tay")

        # Other common truncated syllables & contextual disambiguation
        self.assertEqual(pre.preprocess_sentence("t đượ nghỉ học")[0], "t được nghỉ học")
        self.assertEqual(pre.preprocess_sentence("t dduowj nghỉ học")[0], "t được nghỉ học")
        self.assertEqual(pre.preprocess_sentence("ngườ việt nam")[0], "người việt nam")
        self.assertEqual(pre.preprocess_sentence("t muố đi ngủ")[0], "t muốn đi ngủ")
        self.assertEqual(pre.preprocess_sentence("ăn cơm muố mè")[0], "ăn cơm muối mè")
        self.assertEqual(pre.preprocess_sentence("học tiếng việ")[0], "học tiếng việt")
        self.assertEqual(pre.preprocess_sentence("đi bệnh việ khám")[0], "đi bệnh viện khám")
        self.assertEqual(pre.preprocess_sentence("làm công việ mới")[0], "làm công việc mới")
        self.assertEqual(pre.preprocess_sentence("lên trườ học")[0], "lên trường học")
        self.assertEqual(pre.preprocess_sentence("nhưg mà bận rồi")[0], "nhưng mà bận rồi")

    def test_spacebar_boundary_shift_realignment(self) -> None:
        pre = TelexKeystrokePreprocessor()
        # 1. Right-shift (Space pressed late: first char(s) of next word stuck to previous word)
        self.assertEqual(pre.preprocess_sentence("goij al af laf laf ai?")[0], "gọi a là là là ai?")
        self.assertEqual(pre.preprocess_sentence("goij el af")[0], "gọi e là")
        self.assertEqual(pre.preprocess_sentence("dih ocj")[0], "di học")
        self.assertEqual(pre.preprocess_sentence("tkh oong")[0], "t không")

        # 2. Left-shift (Space pressed early: last char(s) of previous word jumped onto next word)
        self.assertEqual(pre.preprocess_sentence("la fai")[0], "là ai")
        self.assertEqual(pre.preprocess_sentence("khoon gbieets")[0], "không biết")
        self.assertEqual(pre.preprocess_sentence("nhu wvaayj")[0], "như vậy")

        # 3. Anti-false-shift guards: MUST NOT shift across normal typos like 'phor bod' or 'v trio'
        self.assertEqual(pre.preprocess_sentence("ăn phor bod ko")[0], "ăn phor bod ko")
        self.assertEqual(pre.preprocess_sentence("cos hieueo hk v trio")[0], "có hieueo hk v troi")

    def test_echo_char_trim_and_vowel_debounce(self) -> None:
        pre = TelexKeystrokePreprocessor()
        # 1. Echoed extra char in Telex ('dudnjgu' -> 'đụng', 'muooons' -> 'muốn')
        self.assertEqual(pre.preprocess_sentence("không cần dudnjgu quá nhiều")[0], "không cần đụng quá nhiều")
        self.assertEqual(pre.preprocess_sentence("bây giờ muooons test")[0], "bây giờ muốn test")

        # 2. Inline Telex ('cujc' -> 'cục', 'aro' -> 'ảo') & vowel double-tap bounce ('maasy aro' -> 'máy ảo')
        self.assertEqual(pre.preprocess_sentence("một cái cujc gì đó")[0], "một cái cục gì đó")
        self.assertEqual(pre.preprocess_sentence("lm trên maasy aro")[0], "lm trên máy ảo")
        # Must keep genuine 'mấy' when NOT in a bounced-vowel compound!
        self.assertEqual(pre.preprocess_sentence("có maasy người")[0], "có mấy người")


if __name__ == "__main__":
    unittest.main()

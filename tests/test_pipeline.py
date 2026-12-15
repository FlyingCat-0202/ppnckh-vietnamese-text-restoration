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

    def test_unikey_on_missed_tone_and_circumflex_debounce(self) -> None:
        pre = TelexKeystrokePreprocessor()
        # UniKey-ON stop-coda missed tone ('đươc'->'được', 'biêt'->'biết', 'viêc'->'việc')
        self.assertEqual(pre.preprocess_sentence("ko làm đươc viêc này")[0], "ko làm được việc này")
        self.assertEqual(pre.preprocess_sentence("mình ko biêt nữa")[0], "mình ko biết nữa")
        # UniKey-ON ghost toneless modified-vowel typos ('trơi'->'trời', 'bây giơ'->'bây giờ')
        self.assertEqual(pre.preprocess_sentence("hôm nay trơi đẹp quá")[0], "hôm nay trời đẹp quá")
        self.assertEqual(pre.preprocess_sentence("bây giơ tính sao")[0], "bây giờ tính sao")
        # UniKey-ON circumflex double-tap bounce ('mấy ảo' -> 'máy ảo', while keeping 'mấy người')
        self.assertEqual(pre.preprocess_sentence("bạn phải lm trên mấy ảo")[0], "bạn phải lm trên máy ảo")
        self.assertEqual(pre.preprocess_sentence("có mấy người ở đây")[0], "có mấy người ở đây")
        # UniKey-ON w-before-o ('mưới'->'mới', 'lướp'->'lớp') & stray-w horn ('nhực'->'nhục', 'giứp'->'giúp')
        self.assertEqual(pre.preprocess_sentence("mưới chuyên sâu cho tiếng anh à")[0], "mới chuyên sâu cho tiếng anh à")
        self.assertEqual(pre.preprocess_sentence("qua nhực nhã")[0], "qua nhục nhã")
        self.assertEqual(pre.preprocess_sentence("học lướp mấy rồi")[0], "học lớp mấy rồi")
        self.assertEqual(pre.preprocess_sentence("giứp mình với")[0], "giúp mình với")
        # Must keep genuine Vietnamese 'ươ*' and 'ưc' words untouched!
        self.assertEqual(pre.preprocess_sentence("mười người dưới nước")[0], "mười người dưới nước")
        self.assertEqual(pre.preprocess_sentence("đau nhức thực sự")[0], "đau nhức thực sự")
        # Real-word UniKey vowel-modifier slips ('nghe lồi' -> 'nghe lời', plus selective SLM demotion)
        self.assertEqual(
            pre.preprocess_sentence("gemini là một th ngu ko bt nghe lồi chủ nhân")[0],
            "gemini là một th ngu ko bt nghe lời chủ nhân",
        )
        self.assertEqual(pre.demote_suspect_unikey_modifiers("bình thồng thôi"), "bình thong thôi")
        self.assertEqual(pre.demote_suspect_unikey_modifiers("nội dung nào vảo PR nào"), "nội dung nào vao PR nào")
        # Mid-sentence capitalized proper names ('chị Vân') must NEVER be demoted!
        self.assertEqual(pre.demote_suspect_unikey_modifiers("hỏi chị Vân xem sao"), "hỏi chị Vân xem sao")
        # Vowel compound plain->circumflex ('trời đát' -> 'trời đất')
        self.assertEqual(pre.preprocess_sentence("ôi trời đát")[0], "ôi trời đất")

    def test_lazykeyboard_reverse_ime_vni_viqr_and_surgical_guardrail(self) -> None:
        from src.keystroke_guardrail import apply_surgical_keystroke_guardrail

        pre = TelexKeystrokePreprocessor()
        # 1. Reverse-IME English restoration ('mêting'->'meeting', 'rêviư'->'review', 'ưeb'->'web', 'ưao'->'wao')
        self.assertEqual(
            pre.preprocess_sentence("mai con` phair mêting và rêviư ưeb ưao")[0],
            "mai còn phải meeting và review web wao",
        )
        # 2. VNI & Expressive key-hold ('d9i ho5c mafff' -> 'đi học mà')
        self.assertEqual(pre.preprocess_sentence("ko d9i ho5c đâu mafff")[0], "ko đi học đâu mà")

        # 3. Surgical Keystroke Guardrail blocks hallucination ('dduocjw'->'chuyển') & Active-IME over-correction ('cho'->'chỗ')
        guarded, _ = apply_surgical_keystroke_guardrail(
            raw_input="t ko đi học dduocjw đâu",
            pre_slm_text="t ko đi học dduocjw đâu",
            slm_pred="t ko đi học chuyển đâu",
        )
        self.assertEqual(guarded, "t ko đi học dduocjw đâu")

        guarded_ime, _ = apply_surgical_keystroke_guardrail(
            raw_input="đọc PR mới của hoàng và cho biết với comment",
            pre_slm_text="đọc PR mới của hoàng và cho biết với comment",
            slm_pred="đọc PR mới của hoàng và chỗ biết với comment",
        )
        self.assertEqual(guarded_ime, "đọc PR mới của hoàng và cho biết với comment")

        # 4. Prior dialogue turn containing 'tại chỗ' MUST NEVER turn next turn's 'cho biết' into 'chỗ biết'!
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = UserStyleMemory(
                storage_path=Path(tmpdir) / "style.json",
                replay_buffer_path=Path(tmpdir) / "replay.jsonl",
            )
            eng = PersonalizedDialogueSLM(style_memory=mem)
            eng.add_partner_turn("ban_than", "đọc vào là khác ngay tại chỗ\u200b")
            res = eng.suggest("đọc PR mưới của hoàng và cho biết\u200b", contact_id="ban_than")
            self.assertIn("cho biết", res.final_output)
            self.assertNotIn("chỗ biết", res.final_output)

    def test_english_protection_delete_and_windows_ime_corruptions(self) -> None:
        from src.english_lexicon import is_english_word
        from src.keystroke_guardrail import apply_surgical_keystroke_guardrail

        splitter = VietnameseWordSplitter()
        pre = TelexKeystrokePreprocessor()

        # 1. English words & inflections (plus unknown CV+CV foreign words like 'karate') MUST NEVER split!
        for en_tok in ("delete", "deleted", "deleting", "backspace", "remote", "home", "time", "demo", "sudo", "karate"):
            self.assertEqual(splitter.split_token(en_tok), [en_tok], f"Falsely split English word: {en_tok}")

        # 2. Raw Vietnamese Telex ('vis', 'nhuw', 'suawr', 'thif', 'nos', 'laf') must NEVER be misclassified as English!
        for vn_tx in ("vis", "duj", "nhuw", "thif", "nos", "suawr", "laf", "cho", "con", "ban"):
            self.assertFalse(is_english_word(vn_tx), f"Vietnamese token misclassified as English: {vn_tx}")

        # 3. Both UniKey ('dêlte') and Windows 10/11 Built-in IME ('delêt', 'delête') restore to 'delete'!
        self.assertEqual(
            pre.preprocess_sentence("vis duj nhuw delete thif nos suawr laf")[0],
            "ví dụ như delete thì nó sửa là",
        )
        self.assertEqual(
            pre.preprocess_sentence("bấm nút delêt hoặc delête hoặc dêlte")[0],
            "bấm nút delete hoặc delete hoặc delete",
        )

        # 4. Variable-length guardrail reverts SLM multi-word split ('delete' -> 'lề trét') back to 'delete'!
        repaired, _ = apply_surgical_keystroke_guardrail(
            raw_input="ví dụ như delete thì nó sửa là",
            pre_slm_text="ví dụ như delete thì nó sửa là",
            slm_pred="ví dụ như lề trét thì nó sửa là",
        )
        self.assertEqual(repaired, "ví dụ như delete thì nó sửa là")

    def test_viterbi_bilingual_lid_and_illegal_syllable_guardrail(self) -> None:
        from src.keystroke_guardrail import apply_surgical_keystroke_guardrail
        from src.language_identifier import get_language_identifier

        lid = get_language_identifier()
        eng = PersonalizedDialogueSLM()

        # 1. Pure English prompts ('how does', 'can you check it for me') MUST NEVER be altered!
        for en_prompt in (
            "how does",
            "how does this connection participate in another transaction",
            "can you check it for me",
            "what is this",
        ):
            self.assertTrue(lid.is_predominantly_english(en_prompt), f"Failed LID on: {en_prompt}")
            res = eng.suggest(en_prompt)
            self.assertEqual(res.final_output, en_prompt)

        # 2. Mixed VI + EN code-switching preserves English island ('how does', 'why it does not work')
        pre = TelexKeystrokePreprocessor()
        self.assertEqual(
            pre.preprocess_sentence("cho t hoir how does casi transaction nayf chayj v")[0],
            "cho t hỏi how does cái transaction này chạy v",
        )
        self.assertEqual(
            pre.preprocess_sentence("t ko bt why it does not work lun as")[0],
            "t ko bt why it does not work lun á",
        )

        # 3. Illegal non-Vietnamese syllable hallucinations ('đôé', 'thằngng') are surgically blocked!
        guarded_illegal, _ = apply_surgical_keystroke_guardrail(
            raw_input="how does",
            pre_slm_text="how does",
            slm_pred="hô đôé",
        )
        self.assertEqual(guarded_illegal, "how does")

    def test_grammarly_daemon_state_diffs_code_skip_and_commit(self) -> None:
        from scripts.grammarly_daemon import GrammarlyDaemonState, looks_like_code_or_url

        # 1. Code, CLI commands, and URLs are skipped cleanly
        self.assertTrue(looks_like_code_or_url("git push -u origin main"))
        self.assertTrue(looks_like_code_or_url("https://github.com/FlyingCat-0202/repo"))
        self.assertTrue(looks_like_code_or_url("def compute_loss(x, y):"))
        self.assertFalse(looks_like_code_or_url("laajp trinhf trene android ko caanf dudnjgu code"))

        with tempfile.TemporaryDirectory() as tmpdir:
            mem = UserStyleMemory(
                storage_path=Path(tmpdir) / "style.json",
                replay_buffer_path=Path(tmpdir) / "replay.jsonl",
            )
            eng = PersonalizedDialogueSLM(style_memory=mem)
            state = GrammarlyDaemonState(eng, model_label="unit-test")

            # 2. Suggestion produces word-level diffs
            res = state.suggest("bạn phải lm trên mấy ảo", contact_id="ban_than")
            self.assertTrue(res["has_changes"])
            self.assertEqual(res["suggestion"], "bạn phải lm trên máy ảo")
            self.assertTrue(any(d["op"] == "replace" and d["new"] == "máy" for d in res["diffs"]))

            # 3. Post-edit commit updates UserStyleMemory and invalidates cache
            commit_res = state.commit_feedback(
                raw_text="mai di da banh ko m",
                ai_suggestion="mai đi đã bảnh ko m",
                user_final="mai đi đá banh ko m",
                contact_id="ban_than",
            )
            self.assertTrue(commit_res["ok"])
            self.assertGreaterEqual(len(commit_res["learned"]), 1)

    def test_right_ctx_trigram_lookup_and_anti_overfit_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = UserStyleMemory(
                storage_path=Path(tmpdir) / "style.json",
                replay_buffer_path=Path(tmpdir) / "replay.jsonl",
                learning_rate=2.5,
                max_weight=5.0,
                min_hard_rule_count=2,
            )
            # 1. Populate ONLY right_ctx_weights (3-part key) and verify cand_pool retrieves it
            mem._bump(mem.right_ctx_weights, "ăn||chao||nóng", "cháo", 3.5)
            refined, notes = mem.apply_learned_overrides(
                raw_words=["ăn", "chao", "nóng"],
                current_words=["ăn", "chảo", "nóng"],
                contact_id="ban_than",
            )
            self.assertEqual(refined, ["ăn", "cháo", "nóng"])
            self.assertTrue(any("cháo" in n for n in notes))

            # 2. Repeated updates clip at max_weight instead of growing unboundedly
            for _ in range(10):
                mem._bump(mem.global_word_weights, "testw", "tết", 2.5)
            self.assertEqual(mem.global_word_weights["testw"]["tết"], 5.0)

            # 3. Single style edit must NOT hard-lock teencode_expand; second consistent edit promotes it
            mem.learn_from_feedback(
                raw_input="t ko di",
                ai_output="t ko đi",
                user_final="t không đi",
                contact_id="ban_than",
                persist=False,
            )
            self.assertNotIn("ko", mem.contact_profiles["ban_than"]["teencode_expand"])
            mem.learn_from_feedback(
                raw_input="m ko di",
                ai_output="m ko đi",
                user_final="m không đi",
                contact_id="ban_than",
                persist=False,
            )
            self.assertEqual(mem.contact_profiles["ban_than"]["teencode_expand"].get("ko"), "không")

    def test_en_mask_preserves_learned_personal_entity_casing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = UserStyleMemory(
                storage_path=Path(tmpdir) / "style.json",
                replay_buffer_path=Path(tmpdir) / "replay.jsonl",
            )
            eng = PersonalizedDialogueSLM(style_memory=mem)
            r1 = eng.suggest("da em da cap nhat xong slm roi thay", contact_id="giang_vien")
            eng.commit_user_turn(
                raw_input="da em da cap nhat xong slm roi thay",
                ai_suggestion=r1.final_output,
                user_final_text="dạ em đã cập nhật xong SLM rồi thầy",
                contact_id="giang_vien",
                persist=False,
            )
            self.assertEqual(mem.personal_entities.get("slm"), "SLM")

            # Next turn: LID tags 'slm' as EN, yet learned personal entity 'SLM' MUST survive en_mask!
            r2 = eng.suggest("da mo hinh slm chay nhanh va ko ton ram thay oi", contact_id="giang_vien")
            self.assertIn("SLM", r2.final_output.split())
            self.assertNotIn("slm", r2.final_output.split())

    def test_prepare_training_data_leakage_filter_and_corpus_bigrams(self) -> None:
        from scripts.prepare_training_data import filter_eval_leakage
        from src.contextual_scorer import StatisticalCollocationScorer

        excluded = ["hôm nay đi ăn phở bò với bạn bè rất vui"]
        candidates = [
            "hôm nay đi ăn phở bò với bạn bè rất vui",       # exact duplicate
            "hom nay di an pho bo voi ban be rat vui",       # diacritic-stripped duplicate
            "hôm nay đi ăn phở bò với bạn bè ở quận nhất",   # high 4-gram overlap near-duplicate
            "sinh viên khoa công nghệ thông tin làm đồ án",  # unrelated clean sentence
        ]
        kept, n_removed = filter_eval_leakage(candidates, excluded)
        self.assertEqual(n_removed, 3)
        self.assertEqual(kept, ["sinh viên khoa công nghệ thông tin làm đồ án"])

        # Empty / disabled curated bigrams must NOT silently fall back to hardcoded CONVERSATIONAL_BIGRAMS
        empty_stat = StatisticalCollocationScorer(use_curated_bigrams=False)
        self.assertEqual(empty_stat.bigrams, {})
        explicit_empty = StatisticalCollocationScorer(bigrams={})
        self.assertEqual(explicit_empty.bigrams, {})

        # Data-driven corpus bigrams learn strictly from provided clean sentences
        corpus_stat = StatisticalCollocationScorer.from_corpus(
            ["bánh cuốn nóng ngon lắm", "ăn bánh cuốn nóng buổi sáng"],
            min_count=2,
        )
        self.assertIn(("bánh", "cuốn"), corpus_stat.bigrams)
        self.assertIn(("cuốn", "nóng"), corpus_stat.bigrams)
        self.assertNotIn(("phở", "bò"), corpus_stat.bigrams)


if __name__ == "__main__":
    unittest.main()

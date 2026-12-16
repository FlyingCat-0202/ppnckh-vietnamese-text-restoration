"""Contextual Reranker & Two-Stage Hybrid Normalization Pipeline (ViTelex-SLM).

Implements the Noisy Channel Model:
    y* = argmax_{y in C(x)} [ alpha * log P_LM(y | context) + beta * log P_err(x | y) ]

Provides three interchangeable contextual scoring backends:
1. StatisticalCollocationScorer (Zero external dependencies, < 2ms/sentence):
   Uses Viterbi joint decoding over Vietnamese syllable unigrams + conversational bigrams/trigrams.
2. BamiBERTMLMScorer (Hugging Face Transformers: Qualcomm-AI-Research/BamiBERT or PhoBERT):
   Computes bidirectional masked pseudo-log-likelihood for top-K candidates in batched mode.
3. Seq2SeqFallbackAdapter (Optional Stage 2 Slow Path: BARTpho / nrl-ai Nom / ViT5):
   Invoked ONLY when Stage 1 flags low confidence on heavy teencode / multi-word rewrites.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .candidate_generator import Candidate, VietnameseCandidateGenerator
from .telex_preprocessor import TelexKeystrokePreprocessor
from .vietnamese_phonology import (
    build_syllable_lexicon,
    is_valid_vietnamese_syllable,
    normalize_nfc,
    strip_all_diacritics,
)
from .word_splitter import VietnameseWordSplitter

# Tokenizer separating words (including accented Vietnamese & hyphenated words) from punctuation/spaces
_TOKEN_RE = re.compile(r"([A-Za-zÀ-ỹà-ỹĐđ0-9_@#/:\.-]+)|(\s+|[^\w\s])", re.UNICODE)


@dataclass
class EditSuggestion:
    token_index: int
    original: str
    replacement: str
    channel: str
    confidence: float
    explanation: str
    top_candidates: List[Tuple[str, float, str]] = field(default_factory=list)


@dataclass
class NormalizationResult:
    original: str
    normalized: str
    mode: str
    edits: List[EditSuggestion]
    latency_ms: float
    used_slow_path: bool = False
    mean_confidence: float = 1.0


# Curated everyday Vietnamese conversational bigrams (log-boost weights) for the zero-dep Viterbi baseline.
# In full research training, replace/augment this with a KenLM 3-gram trained on Vietnamese social media
# OR use BamiBERTMLMScorer (--scorer bamibert) for full contextual neural scoring.
CONVERSATIONAL_BIGRAMS: Dict[Tuple[str, str], float] = {
    # Food & daily life
    ("phở", "bò"): 4.8, ("bún", "bò"): 4.6, ("thịt", "bò"): 4.5, ("lẩu", "bò"): 4.3,
    ("ăn", "phở"): 4.2, ("ăn", "cơm"): 4.5, ("ăn", "bún"): 4.0, ("ăn", "sáng"): 4.2,
    ("ăn", "trưa"): 4.2, ("ăn", "tối"): 4.2, ("đi", "ăn"): 4.2, ("đi", "chơi"): 4.2,
    ("đi", "học"): 4.5, ("đi", "làm"): 4.5, ("đi", "ngủ"): 4.5, ("đi", "về"): 4.0,
    ("uống", "nước"): 4.2, ("trà", "sữa"): 4.8, ("cà", "phê"): 4.8, ("uống", "trà"): 3.8,
    ("bánh", "mì"): 4.6, ("cơm", "tấm"): 4.2, ("nước", "ngọt"): 4.0,
    # Time expressions
    ("hôm", "nay"): 5.0, ("hôm", "qua"): 4.8, ("ngày", "mai"): 4.6, ("tối", "nay"): 4.6,
    ("sáng", "nay"): 4.5, ("chiều", "nay"): 4.5, ("trưa", "nay"): 4.4, ("bây", "giờ"): 4.8,
    ("bao", "giờ"): 4.6, ("thời", "gian"): 4.8, ("tuần", "sau"): 4.2, ("tuần", "này"): 4.2,
    ("tháng", "này"): 4.0, ("cuối", "tuần"): 4.5,
    # Teencode disambiguation anchors (bt, hok, đk, ck, ...)
    ("không", "biết"): 5.2, ("chưa", "biết"): 4.8, ("có", "biết"): 4.6, ("biết", "làm"): 4.4,
    ("biết", "đâu"): 4.2, ("biết", "chưa"): 4.2, ("biết", "rồi"): 4.4, ("biết", "không"): 4.3,
    ("thấy", "bình"): 4.4, ("vẫn", "bình"): 4.4, ("rất", "bình"): 4.2, ("cũng", "bình"): 4.3,
    ("bình", "thường"): 5.2, ("thường", "thôi"): 4.0, ("thường", "mà"): 3.8,
    ("làm", "bài"): 4.8, ("xong", "bài"): 4.6, ("nộp", "bài"): 4.7, ("có", "bài"): 4.2,
    ("bài", "tập"): 5.2, ("tập", "chưa"): 4.0, ("tập", "xong"): 4.0, ("tập", "nhóm"): 4.2,
    ("có", "đi"): 4.2, ("đi", "không"): 4.5, ("ăn", "không"): 4.2, ("được", "không"): 4.6,
    ("vui", "không"): 4.0, ("ổn", "không"): 4.2, ("rảnh", "không"): 4.4, ("xong", "chưa"): 4.6,
    ("đang", "đi"): 4.0, ("đang", "học"): 4.5, ("học", "bài"): 4.5, ("học", "nhóm"): 4.3,
    ("đăng", "ký"): 5.0, ("ký", "môn"): 4.2, ("ký", "học"): 4.0, ("ký", "tài"): 4.0,
    ("chuyển", "khoản"): 5.0, ("khoản", "cho"): 4.2, ("khoản", "nhé"): 4.0, ("khoản", "nha"): 4.0,
    ("tiền", "nhé"): 3.5, ("gửi", "tiền"): 4.0,
    # Common grammatical / conversational collocations
    ("không", "được"): 4.8, ("được", "rồi"): 4.6, ("được", "chưa"): 4.4, ("được", "nha"): 4.2,
    ("được", "nhé"): 4.2, ("được", "lắm"): 4.0, ("vui", "lắm"): 4.4, ("vui", "quá"): 4.6,
    ("ngon", "quá"): 4.5, ("mệt", "quá"): 4.5, ("khó", "quá"): 4.4, ("gấp", "quá"): 4.4,
    ("đẹp", "quá"): 4.4, ("nhanh", "quá"): 4.2, ("chậm", "quá"): 4.2, ("buồn", "quá"): 4.4,
    ("như", "thế"): 4.8, ("thế", "nào"): 5.0, ("làm", "sao"): 4.6, ("tại", "sao"): 4.8,
    ("mọi", "người"): 5.2, ("người", "ta"): 4.6, ("người", "việt"): 4.8, ("người", "yêu"): 4.6,
    ("tiếng", "việt"): 5.2, ("việt", "nam"): 5.0, ("văn", "bản"): 5.0, ("ngôn", "ngữ"): 5.0,
    ("ngữ", "cảnh"): 5.0, ("mô", "hình"): 5.0, ("nhỏ", "nhưng"): 3.6, ("chuẩn", "hóa"): 4.8,
    ("khôi", "phục"): 4.8, ("chính", "tả"): 4.8, ("sửa", "lỗi"): 4.8, ("lỗi", "gõ"): 4.4,
    ("gõ", "phím"): 4.6, ("bàn", "phím"): 4.6, ("nhắn", "tin"): 4.8, ("gọi", "điện"): 4.6,
    ("điện", "thoại"): 5.0, ("trả", "lời"): 4.8, ("xin", "lỗi"): 5.0, ("cảm", "ơn"): 5.2,
    ("bài", "này"): 4.3, ("câu", "này"): 4.2, ("làm", "bài"): 4.6, ("làm", "việc"): 4.6,
    ("học", "tập"): 4.6, ("nghiên", "cứu"): 5.0, ("khoa", "học"): 5.0, ("sinh", "viên"): 5.0,
    ("giảng", "viên"): 4.8, ("đại", "học"): 4.8, ("công", "ty"): 4.8, ("gia", "đình"): 4.8,
    ("sinh", "nhật"): 4.8, ("với", "mọi"): 4.2, ("cho", "mình"): 4.3, ("cho", "tôi"): 4.2,
    ("cho", "bạn"): 4.0, ("của", "mình"): 4.2, ("của", "tôi"): 4.2, ("của", "bạn"): 4.2,
    ("mình", "không"): 4.2, ("tôi", "không"): 4.3, ("tao", "không"): 4.2, ("mày", "có"): 4.2,
    ("mày", "làm"): 4.2, ("nhiều", "lắm"): 5.0, ("bạn", "nhiều"): 4.4, ("đến", "trễ"): 4.8,
    ("tới", "trễ"): 4.8, ("trễ", "một"): 4.2, ("mình", "đến"): 4.0,
    # Everyday contextual disambiguation examples (for fallback stat scorer; full context is learned by BamiBERT!)
    ("đỗ", "xe"): 5.2, ("muốn", "đỗ"): 4.4, ("chỗ", "đỗ"): 4.8, ("bãi", "đỗ"): 5.0,
    ("đổ", "xăng"): 5.2, ("đổ", "rác"): 4.8, ("đổ", "nước"): 4.6, ("xe", "máy"): 4.8,
    ("bị", "ngu"): 5.2, ("có", "bị"): 4.6, ("ngu", "ko"): 4.5, ("ngu", "không"): 4.5,
    ("ngu", "quá"): 4.4, ("ngu", "vãi"): 4.5, ("ngu", "thế"): 4.4, ("buồn", "ngủ"): 5.0,
    ("t", "muốn"): 4.2, ("t", "đi"): 4.2, ("t", "ăn"): 4.0, ("t", "ko"): 4.2,
    ("m", "có"): 4.2, ("m", "đi"): 4.2, ("m", "làm"): 4.2, ("đi", "gặp"): 4.4,
    ("gặp", "bạn"): 4.6, ("bò", "ko"): 4.4, ("được", "ko"): 4.6, ("ăn", "ko"): 4.2,
    ("bạn", "có"): 4.2, ("mình", "đang"): 4.2, ("tôi", "đang"): 4.2, ("mình", "thấy"): 4.2,
    ("nhưng", "mà"): 4.6, ("có", "thể"): 4.8, ("phải", "làm"): 4.2, ("cần", "làm"): 4.0,
    ("muốn", "đi"): 4.2, ("thích", "ăn"): 4.2, ("rất", "vui"): 4.2, ("rất", "ngon"): 4.2,
    ("không", "vui"): 4.2, ("rất", "tốt"): 4.4, ("quá", "trời"): 4.4, ("về", "nhà"): 4.6,
    ("ở", "nhà"): 4.6, ("ra", "ngoài"): 4.4, ("lên", "trường"): 4.4, ("đến", "trường"): 4.4,
    ("nộp", "báo"): 4.4, ("báo", "cáo"): 4.8, ("làm", "xong"): 4.4, ("xong", "rồi"): 4.6,
    ("rồi", "nha"): 4.2, ("rồi", "nhé"): 4.2, ("rồi", "ạ"): 4.2, ("nha", "mọi"): 3.8,
    ("tối", "nay"): 4.6, ("mai", "có"): 4.0, ("hôm", "nay"): 5.0, ("tôi", "đi"): 4.0,
    ("mình", "đi"): 4.0, ("tao", "đi"): 4.0, ("đi", "nha"): 4.0, ("đi", "nhé"): 4.0,
    ("không", "có"): 4.6, ("chưa", "có"): 4.4, ("sắp", "xong"): 4.4, ("vừa", "xong"): 4.2,
    ("bị", "lỗi"): 4.6, ("sửa", "xong"): 4.2, ("đọc", "sách"): 4.4, ("viết", "bài"): 4.4,
    ("gửi", "cho"): 4.2, ("nhắn", "cho"): 4.2, ("hỏi", "bạn"): 4.0, ("giúp", "mình"): 4.4,
    ("giúp", "tôi"): 4.3, ("nhờ", "bạn"): 4.2, ("trời", "mưa"): 4.5, ("trời", "nắng"): 4.4,
    ("mưa", "to"): 4.2, ("nóng", "quá"): 4.4, ("lạnh", "quá"): 4.4, ("đói", "quá"): 4.4,
    ("chán", "quá"): 4.3, ("nhớ", "bạn"): 4.0, ("yêu", "bạn"): 4.0, ("yêu", "em"): 4.2,
    ("yêu", "anh"): 4.2, ("yêu", "vợ"): 4.4, ("đừng", "quên"): 4.5, ("đừng", "lo"): 4.4,
    ("yên", "tâm"): 4.8, ("chắc", "chắn"): 4.8, ("thật", "sự"): 4.6, ("hoàn", "toàn"): 4.6,
    ("bất", "ngờ"): 4.6, ("may", "mắn"): 4.6, ("quan", "trọng"): 4.8, ("đặc", "biệt"): 4.8,
    ("đơn", "giản"): 4.6, ("phức", "tạp"): 4.6, ("hợp", "lý"): 4.6, ("rõ", "ràng"): 4.6,
    ("chi", "tiết"): 4.6, ("đầy", "đủ"): 4.6, ("tối", "ưu"): 4.6, ("hiệu", "suất"): 4.6,
    ("tốc", "độ"): 4.8, ("chính", "xác"): 4.8, ("thực", "tế"): 4.6, ("ứng", "dụng"): 4.6,
    ("thử", "nghiệm"): 4.6, ("đánh", "giá"): 4.6, ("so", "sánh"): 4.6, ("phân", "tích"): 4.6,
    ("kết", "quả"): 4.8, ("vấn", "đề"): 4.8, ("mục", "tiêu"): 4.6, ("giải", "pháp"): 4.8,
    ("phương", "pháp"): 4.8, ("dữ", "liệu"): 4.8, ("hệ", "thống"): 4.8, ("chương", "trình"): 4.8,
    ("phần", "mềm"): 4.8, ("trực", "tuyến"): 4.6, ("tự", "động"): 4.6, ("xử", "lý"): 4.8,
    ("hỗ", "trợ"): 4.8, ("phát", "hiện"): 4.8, ("phát", "triển"): 4.8, ("xây", "dựng"): 4.8,
    ("đồ", "án"): 4.6, ("bảo", "vệ"): 4.6, ("hội", "đồng"): 4.6, ("một", "chút"): 4.4,
    ("một", "xíu"): 4.2, ("một", "tí"): 4.2, ("cảm", "thấy"): 4.6, ("không", "thể"): 4.8,
    ("vẫn", "còn"): 4.4, ("vẫn", "chưa"): 4.4, ("đã", "xong"): 4.3, ("sẽ", "đi"): 4.0,
    ("sẽ", "làm"): 4.1, ("nên", "làm"): 4.0, ("hãy", "thử"): 4.0, ("cứ", "làm"): 4.0,
    ("không", "sao"): 4.6, ("không", "gì"): 4.2, ("làm", "gì"): 4.6, ("ăn", "gì"): 4.6,
    ("nói", "gì"): 4.4, ("có", "gì"): 4.6, ("cái", "gì"): 4.6, ("bị", "sao"): 4.4,
    ("thế", "à"): 4.2, ("vậy", "à"): 4.2, ("đúng", "rồi"): 4.8, ("đúng", "không"): 4.5,
    ("sai", "rồi"): 4.5, ("kịp", "không"): 4.4, ("rảnh", "chưa"): 4.2, ("bận", "quá"): 4.4,
    ("đợi", "mình"): 4.2, ("chờ", "mình"): 4.2, ("chờ", "chút"): 4.2, ("đợi", "chút"): 4.2,
    ("tới", "chưa"): 4.2, ("về", "chưa"): 4.4, ("ngủ", "chưa"): 4.4, ("ăn", "chưa"): 4.4,
    ("dậy", "chưa"): 4.3, ("nhớ", "nha"): 4.0, ("ổn", "áp"): 4.2, ("chốt", "đơn"): 4.4,
    ("chốt", "kèo"): 4.4, ("hủy", "kèo"): 4.4, ("qua", "môn"): 4.6, ("rớt", "môn"): 4.5,
    ("trượt", "môn"): 4.4, ("thi", "xong"): 4.4, ("thi", "cuối"): 4.2, ("cuối", "kỳ"): 4.4,
}


def _preserve_case(original: str, replacement: str) -> str:
    """Transfer simple capitalization pattern (Title Case / UPPER) from original to replacement."""
    if not original or not replacement:
        return replacement
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


class StatisticalCollocationScorer:
    """Fast zero-dependency Viterbi sequence decoder over candidate lattices (< 2ms/sentence)."""

    def __init__(
        self,
        lexicon: Optional[Dict[str, float]] = None,
        bigrams: Optional[Dict[Tuple[str, str], float]] = None,
        alpha_lm: float = 0.55,
        beta_channel: float = 1.00,
        use_curated_bigrams: bool = True,
    ) -> None:
        self.lexicon = lexicon or build_syllable_lexicon()
        if bigrams is not None:
            self.bigrams = bigrams
        else:
            self.bigrams = CONVERSATIONAL_BIGRAMS if use_curated_bigrams else {}
        self.alpha_lm = alpha_lm
        self.beta_channel = beta_channel

    @classmethod
    def from_corpus(
        cls,
        clean_sentences: Sequence[str],
        min_count: int = 2,
        max_bigrams: int = 50000,
        lexicon: Optional[Dict[str, float]] = None,
        alpha_lm: float = 0.55,
        beta_channel: float = 1.00,
    ) -> "StatisticalCollocationScorer":
        """Build a data-driven bigram table strictly from a clean training corpus (avoids hardcoded eval leakage)."""
        counts: Counter = Counter()
        for sent in clean_sentences:
            toks = [w for w in normalize_nfc(sent.lower()).split() if w.isalpha()]
            for i in range(len(toks) - 1):
                counts[(toks[i], toks[i + 1])] += 1

        learned: Dict[Tuple[str, str], float] = {}
        for pair, cnt in counts.most_common(max_bigrams):
            if cnt < min_count:
                break
            learned[pair] = round(min(5.2, 1.5 + math.log(cnt)), 3)
        return cls(
            lexicon=lexicon,
            bigrams=learned,
            alpha_lm=alpha_lm,
            beta_channel=beta_channel,
            use_curated_bigrams=False,
        )

    def _unigram_score(self, phrase: str) -> float:
        parts = phrase.lower().split()
        if not parts:
            return -5.0
        # Average normalized log-prior of component syllables
        scores = [(self.lexicon.get(p, 3.8) - 8.0) * 0.45 for p in parts]
        internal_bg = 0.0
        for i in range(len(parts) - 1):
            internal_bg += self.bigrams.get((parts[i], parts[i + 1]), 0.0) * 0.30
        return (sum(scores) / len(scores)) + internal_bg

    def _transition_score(self, prev_phrase: str, curr_phrase: str) -> float:
        prev_last = prev_phrase.lower().split()[-1]
        curr_first = curr_phrase.lower().split()[0]
        return self.bigrams.get((prev_last, curr_first), 0.0)

    def decode(
        self,
        word_tokens: Sequence[str],
        candidate_lists: Sequence[Sequence[Candidate]],
    ) -> Tuple[List[Candidate], List[float]]:
        """Run Viterbi decoding over the token candidate lattice.

        Returns (chosen_candidates, per_token_confidence_margins).
        """
        n = len(word_tokens)
        if n == 0:
            return [], []

        dp: List[List[float]] = []
        backptr: List[List[int]] = []

        # Initialization (t = 0)
        first_cands = candidate_lists[0]
        dp0 = [
            self.alpha_lm * self._unigram_score(c.text) + self.beta_channel * c.channel_log_prob
            for c in first_cands
        ]
        dp.append(dp0)
        backptr.append([-1] * len(first_cands))

        # Recursion (t = 1..n-1)
        for t in range(1, n):
            prev_cands = candidate_lists[t - 1]
            curr_cands = candidate_lists[t]
            dp_t: List[float] = []
            bp_t: List[int] = []
            for c_curr in curr_cands:
                emit = (
                    self.alpha_lm * self._unigram_score(c_curr.text)
                    + self.beta_channel * c_curr.channel_log_prob
                )
                best_val = -1e18
                best_prev = 0
                for j, c_prev in enumerate(prev_cands):
                    trans = self.alpha_lm * self._transition_score(c_prev.text, c_curr.text)
                    val = dp[t - 1][j] + trans + emit
                    if val > best_val:
                        best_val = val
                        best_prev = j
                dp_t.append(best_val)
                bp_t.append(best_prev)
            dp.append(dp_t)
            backptr.append(bp_t)

        # Backtrack best path
        last_best = max(range(len(dp[-1])), key=lambda k: dp[-1][k])
        chosen_indices = [0] * n
        chosen_indices[-1] = last_best
        for t in range(n - 1, 0, -1):
            chosen_indices[t - 1] = backptr[t][chosen_indices[t]]

        chosen: List[Candidate] = [candidate_lists[t][chosen_indices[t]] for t in range(n)]

        # Compute softmax confidence at each position using local path scores
        confidences: List[float] = []
        for t in range(n):
            cands = candidate_lists[t]
            if len(cands) <= 1:
                confidences.append(1.0)
                continue
            prev_text = chosen[t - 1].text if t > 0 else ""
            next_text = chosen[t + 1].text if t + 1 < n else ""
            local_scores: List[float] = []
            for c in cands:
                sc = self.alpha_lm * self._unigram_score(c.text) + self.beta_channel * c.channel_log_prob
                if prev_text:
                    sc += self.alpha_lm * self._transition_score(prev_text, c.text)
                if next_text:
                    sc += self.alpha_lm * self._transition_score(c.text, next_text)
                local_scores.append(sc)
            max_sc = max(local_scores)
            exps = [math.exp(max(s - max_sc, -30.0)) for s in local_scores]
            denom = sum(exps) or 1.0
            confidences.append(exps[chosen_indices[t]] / denom)

        return chosen, confidences


class BamiBERTMLMScorer:
    """Neural Contextual Reranker powered by Qualcomm-AI-Research/BamiBERT (or any HF MLM).

    Uses Bidirectional Masked Language Modeling to score candidate replacements in full
    sentence context without needing external Vietnamese word segmentation!
    """

    def __init__(
        self,
        model_id: str = "Qualcomm-AI-Research/BamiBERT",
        device: Optional[str] = None,
        alpha_lm: float = 0.70,
        beta_channel: float = 1.00,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForMaskedLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "BamiBERTMLMScorer requires `torch` and `transformers`. "
                "Install via `pip install -r requirements.txt` (recommended Python 3.11)."
            ) from exc

        self.torch = torch
        self.model_id = model_id
        self.alpha_lm = alpha_lm
        self.beta_channel = beta_channel
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForMaskedLM.from_pretrained(model_id)
        if self.device == "cuda":
            self.model = self.model.to(self.device, dtype=torch.bfloat16)
        else:
            self.model = self.model.to(self.device)
        self.model.eval()

    def _score_candidate_pll(
        self,
        left_tokens: Sequence[str],
        candidate_text: str,
        right_tokens: Sequence[str],
    ) -> float:
        """Compute normalized Masked Pseudo-Log-Likelihood for a (possibly multi-subword) candidate."""
        torch = self.torch
        cand_ids = self.tokenizer.encode(candidate_text, add_special_tokens=False)
        if not cand_ids:
            return -15.0

        left_str = " ".join(left_tokens)
        right_str = " ".join(right_tokens)
        mask_tok = self.tokenizer.mask_token

        # Batch-mask each subword of `candidate_text` once and average log-probs
        batch_inputs: List[str] = []
        target_subword_ids: List[int] = []
        cand_subtokens = self.tokenizer.convert_ids_to_tokens(cand_ids)

        for k, tid in enumerate(cand_ids):
            masked_cand_ids = list(cand_ids)
            masked_cand_ids[k] = self.tokenizer.mask_token_id
            # Build clean input ID sequence directly to avoid spacing/subword mismatch
            left_ids = self.tokenizer.encode(left_str, add_special_tokens=False) if left_str else []
            right_ids = self.tokenizer.encode(right_str, add_special_tokens=False) if right_str else []
            seq = (
                [self.tokenizer.cls_token_id]
                + left_ids
                + masked_cand_ids
                + right_ids
                + [self.tokenizer.sep_token_id]
            )
            batch_inputs.append(seq)
            target_subword_ids.append(tid)

        max_len = max(len(s) for s in batch_inputs)
        pad_id = self.tokenizer.pad_token_id or 0
        padded = [s + [pad_id] * (max_len - len(s)) for s in batch_inputs]
        attn = [[1] * len(s) + [0] * (max_len - len(s)) for s in batch_inputs]

        input_ids = torch.tensor(padded, dtype=torch.long, device=self.device)
        attention_mask = torch.tensor(attn, dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
            log_probs = torch.log_softmax(logits.float(), dim=-1)

        total_lp = 0.0
        for row_idx, tid in enumerate(target_subword_ids):
            mask_positions = (input_ids[row_idx] == self.tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
            if len(mask_positions) > 0:
                pos = int(mask_positions[0].item())
                total_lp += float(log_probs[row_idx, pos, tid].item())
            else:
                total_lp += -10.0

        return total_lp / max(len(cand_ids), 1)

    def decode(
        self,
        word_tokens: Sequence[str],
        candidate_lists: Sequence[Sequence[Candidate]],
    ) -> Tuple[List[Candidate], List[float]]:
        """Iteratively rescore suspicious / multi-candidate positions using BamiBERT MLM."""
        working = [cands[0].text for cands in candidate_lists]
        chosen: List[Candidate] = [cands[0] for cands in candidate_lists]
        confidences: List[float] = [1.0] * len(word_tokens)

        for i, cands in enumerate(candidate_lists):
            if len(cands) <= 1:
                continue
            # Fast-skip already clean, confident keep-only tokens to preserve low latency
            if (
                cands[0].channel in ("protected", "casual_keep")
                or (cands[0].channel == "keep" and len(cands) == 1)
            ):
                continue

            left = working[:i]
            right = working[i + 1:]
            top_cands = list(cands[:6])  # Cap to top-6 candidates for real-time speed
            scores: List[float] = []
            for cand in top_cands:
                lm_lp = self._score_candidate_pll(left, cand.text, right)
                total = self.alpha_lm * lm_lp + self.beta_channel * cand.channel_log_prob
                scores.append(total)

            best_idx = max(range(len(scores)), key=lambda k: scores[k])
            max_sc = scores[best_idx]
            exps = [math.exp(max(s - max_sc, -30.0)) for s in scores]
            conf = exps[best_idx] / (sum(exps) or 1.0)

            chosen[i] = top_cands[best_idx]
            working[i] = top_cands[best_idx].text
            confidences[i] = conf

        return chosen, confidences


class Seq2SeqFallbackAdapter:
    """Optional Stage 2 Slow Path (e.g., nrl-ai/vn-spell-correction-small or vinai/bartpho-syllable)."""

    def __init__(self, model_id: str = "nrl-ai/vn-spell-correction-small", device: Optional[str] = None) -> None:
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Seq2SeqFallbackAdapter requires `torch` and `transformers`.") from exc

        self.torch = torch
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        if self.device == "cuda":
            self.model = self.model.to(self.device, dtype=torch.bfloat16)
        else:
            self.model = self.model.to(self.device)
        self.model.eval()

    def correct(self, text: str, max_new_tokens: int = 128) -> str:
        torch = self.torch
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=2,
                early_stopping=True,
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


class ViTelexNormalizer:
    """End-to-end Two-Stage Hybrid Vietnamese Text Normalization & Restoration System."""

    def __init__(
        self,
        candidate_generator: Optional[VietnameseCandidateGenerator] = None,
        scorer: Optional[object] = None,
        slow_path: Optional[Seq2SeqFallbackAdapter] = None,
        confidence_threshold: float = 0.52,
        slow_path_trigger_threshold: float = 0.45,
        enable_confidence_gate: bool = True,
    ) -> None:
        self.generator = candidate_generator or VietnameseCandidateGenerator()
        self.splitter = VietnameseWordSplitter(lexicon=self.generator.lexicon)
        self.telex_preprocessor = TelexKeystrokePreprocessor(lexicon=self.generator.lexicon)
        self.scorer = scorer or StatisticalCollocationScorer(lexicon=self.generator.lexicon)
        self.slow_path = slow_path
        self.confidence_threshold = confidence_threshold
        self.slow_path_trigger_threshold = slow_path_trigger_threshold
        self.enable_confidence_gate = enable_confidence_gate

    def _is_sentence_ascii_noisy(self, words: Sequence[str]) -> bool:
        """Heuristic: detect if the sentence was typed mostly without Vietnamese diacritics."""
        vn_candidates = [w for w in words if not self.generator.is_protected_token(w) and w.isalpha()]
        if len(vn_candidates) < 3:
            return False
        ascii_count = sum(1 for w in vn_candidates if w.isascii())
        # In normal accented Vietnamese sentences, ~60-80% of syllables contain diacritics or đ
        return (ascii_count / len(vn_candidates)) >= 0.80

    def normalize(self, text: str, mode: str = "preserve") -> NormalizationResult:
        """Normalize and restore a Vietnamese sentence (`preserve` [default], `casual`, or `formal`)."""
        t0 = time.perf_counter()
        text_orig = normalize_nfc(text)
        text_split, _splits = self.splitter.split_sentence(text_orig)
        text_nfc, _pre_notes = self.telex_preprocessor.preprocess_sentence(text_split)

        # Tokenize while keeping exact non-word spans (spaces, punctuation)
        raw_parts: List[Tuple[bool, str]] = []  # (is_word, token_str)
        for match in _TOKEN_RE.finditer(text_nfc):
            word_part, sep_part = match.group(1), match.group(2)
            if word_part is not None:
                raw_parts.append((True, word_part))
            elif sep_part is not None:
                raw_parts.append((False, sep_part))

        word_positions = [idx for idx, (is_w, _) in enumerate(raw_parts) if is_w]
        words = [raw_parts[idx][1] for idx in word_positions]
        ascii_noisy = self._is_sentence_ascii_noisy(words)

        # Stage 1A: Multi-Channel Candidate Generation
        candidate_lists: List[List[Candidate]] = [
            self.generator.generate(
                w,
                mode=mode,
                max_candidates=12,
                is_sentence_ascii_noisy=ascii_noisy,
            )
            for w in words
        ]

        # Stage 1B: Contextual Reranking (Viterbi Statistical or BamiBERT MLM)
        chosen, confidences = self.scorer.decode(words, candidate_lists)

        # Stage 1C: Confidence Gate (Anti Over-Correction!)
        edits: List[EditSuggestion] = []
        out_parts = list(raw_parts)

        for local_idx, part_idx in enumerate(word_positions):
            orig = words[local_idx]
            orig_low = orig.lower()
            pick = chosen[local_idx]
            conf = confidences[local_idx]
            cands = candidate_lists[local_idx]

            should_apply = pick.text.lower() != orig_low
            # If the original token is ALREADY a valid Vietnamese syllable (not OOV / not teencode),
            # require higher confidence before modifying it (protects against over-correction!).
            if (
                should_apply
                and self.enable_confidence_gate
                and is_valid_vietnamese_syllable(orig_low)
                and not pick.channel.startswith("teencode_")
                and not ascii_noisy
                and conf < self.confidence_threshold
            ):
                should_apply = False

            if should_apply:
                final_tok = _preserve_case(orig, pick.text)
                out_parts[part_idx] = (True, final_tok)
                edits.append(
                    EditSuggestion(
                        token_index=local_idx,
                        original=orig,
                        replacement=final_tok,
                        channel=pick.channel,
                        confidence=round(conf, 4),
                        explanation=pick.explanation,
                        top_candidates=[
                            (c.text, round(c.channel_log_prob, 2), c.channel) for c in cands[:4]
                        ],
                    )
                )

        stage1_text = "".join(tok for _, tok in out_parts)
        mean_conf = sum(confidences) / len(confidences) if confidences else 1.0

        # Stage 2: Optional Slow Path Cascade (only when Stage 1 confidence is low)
        used_slow = False
        final_text = stage1_text
        if self.slow_path is not None and mean_conf < self.slow_path_trigger_threshold:
            final_text = self.slow_path.correct(stage1_text)
            used_slow = True

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return NormalizationResult(
            original=text_orig,
            normalized=final_text,
            mode=mode,
            edits=edits,
            latency_ms=round(latency_ms, 3),
            used_slow_path=used_slow,
            mean_confidence=round(mean_conf, 4),
        )

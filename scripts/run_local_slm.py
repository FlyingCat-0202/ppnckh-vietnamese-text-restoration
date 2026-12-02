"""Fast Local Inference Runner for Personal PC (RTX 4050 6GB or CPU-Only).

Runs models trained on Kaggle / Google Colab directly on your Windows laptop:
1. `--backend onnx`:
   Runs the ~100MB INT8 quantized ViSoBERT / BamiBERT ViRestore model from Notebook 2
   using ONNX Runtime + Constrained Reverse-Telex/QWERTY Candidate Masking (< 12 ms on CPU!).
2. `--backend gguf`:
   Runs the ~400MB-1.1GB Q4_K_M GGUF model (Sailor2-1B / Qwen3-0.6B / Qwen3-1.7B / SeaLLMs-1.5B)
   exported from Notebook 1 via `llama-cpp-python` (GPU offloaded to RTX 4050 or CPU).
3. `--backend cascade`:
   Full 2-Stage NCKH Architecture! Runs Fast Path ONNX (< 12 ms) first; escalates to Smart Path
   GGUF ONLY when Fast Path confidence falls below `--tau` (achieving both ultra-low latency
   and deep generative contextual understanding!).
4. `--backend hf`:
   Runs a merged Hugging Face checkpoint directly via PyTorch/Transformers.

Examples:
    # Run ONNX INT8 ViSoBERT locally (works even without GPU!)
    python scripts/run_local_slm.py --backend onnx --ckpt checkpoints/visobert-virestore-onnx --interactive

    # Run GGUF Q4_K_M (Sailor2-1B / Qwen3-0.6B) locally on RTX 4050
    python scripts/run_local_slm.py --backend gguf --model checkpoints/vitelex_slm_q4_k_m.gguf --interactive

    # Run 2-Stage Cascade (Fast ONNX + Smart GGUF)
    python scripts/run_local_slm.py --backend cascade \
        --ckpt checkpoints/visobert-virestore-onnx \
        --model checkpoints/vitelex_slm_q4_k_m.gguf --interactive
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.candidate_generator import Candidate, VietnameseCandidateGenerator
from src.contextual_scorer import ViTelexNormalizer
from src.telex_preprocessor import TelexKeystrokePreprocessor
from src.vietnamese_phonology import normalize_nfc
from src.word_splitter import VietnameseWordSplitter

DEMO_SENTENCES = [
    "t muon do xe",
    "m co bi ngu ko",
    "t di ngu day mai hoc som",
    "cho nay co bai do xe may ko",
    "m nho di do xang truoc khi ve nha",
    "hnay t di an phor bod vs mn",
    "cau nay sua dduowck ko m",
    "toi nay t push code xong roi review PR nha",
]


class ONNXViRestoreScorer:
    """Ultra-fast CPU/GPU ONNX INT8 Scorer for models exported from Notebook 2 (< 12 ms/sentence!)."""

    def __init__(
        self,
        ckpt_dir: str | Path,
        alpha_neural: float = 1.00,
        beta_channel: float = 0.55,
        keep_gate_bias: float = 0.15,
    ) -> None:
        try:
            import numpy as np
            import onnxruntime as ort
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise SystemExit(
                "Thiếu `onnxruntime`, `numpy` hoặc `transformers`.\n"
                "Cài đặt: pip install onnxruntime numpy transformers sentencepiece"
            ) from exc

        self.np = np
        ckpt = Path(ckpt_dir)
        onnx_path = ckpt / "model_int8.onnx"
        if not onnx_path.exists():
            onnx_path = ckpt / "model_fp32.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"Không tìm thấy model_int8.onnx trong {ckpt}")

        vocab_list = json.loads((ckpt / "syllable_vocab.json").read_text(encoding="utf-8"))
        self.id_to_syl: List[str] = vocab_list
        self.syl_to_id = {s: i for i, s in enumerate(vocab_list)}
        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        avail = ort.get_available_providers()
        chosen_providers = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=chosen_providers)
        self.alpha_neural = alpha_neural
        self.beta_channel = beta_channel
        self.keep_gate_bias = keep_gate_bias

    def _encode_first_subword(self, words: Sequence[str], max_len: int = 160) -> Tuple[List[int], List[int]]:
        tok = self.tokenizer
        bos = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
        eos = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
        ids: List[int] = [bos] if bos is not None else []
        first_idxs: List[int] = []
        limit = max_len - (1 if eos is not None else 0)

        for i, w in enumerate(words):
            piece = w if i == 0 else f" {w}"
            sub = tok.encode(piece, add_special_tokens=False) or tok.encode(w, add_special_tokens=False) or [tok.unk_token_id or 0]
            if len(ids) + len(sub) > limit:
                break
            first_idxs.append(len(ids))
            ids.extend(sub)
        if eos is not None:
            ids.append(eos)
        return ids, first_idxs

    def _log_softmax(self, vec):
        np = self.np
        m = np.max(vec)
        ex = np.exp(vec - m)
        return (vec - m) - np.log(np.sum(ex))

    def decode(
        self,
        word_tokens: Sequence[str],
        candidate_lists: Sequence[Sequence[Candidate]],
    ) -> Tuple[List[Candidate], List[float]]:
        np = self.np
        n = len(word_tokens)
        if n == 0:
            return [], []

        ids, widx = self._encode_first_subword(word_tokens)
        inputs = {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            "word_indices": np.array([widx], dtype=np.int64),
        }
        syl_logits, act_logits = self.session.run(None, inputs)
        syl_logits = syl_logits[0]  # [W, V]
        act_logits = act_logits[0]  # [W, 2]

        chosen: List[Candidate] = []
        confidences: List[float] = []

        for i in range(n):
            cands = candidate_lists[i]
            if not cands:
                continue
            if len(cands) == 1 or cands[0].channel in ("protected", "teencode_preserve", "casual_keep"):
                chosen.append(cands[0])
                confidences.append(1.0)
                continue
            if i >= len(widx):
                chosen.append(cands[0])
                confidences.append(0.5)
                continue

            orig_low = normalize_nfc(word_tokens[i].lower())
            syl_lp = self._log_softmax(syl_logits[i])
            act_lp = self._log_softmax(act_logits[i])
            lp_keep_act = float(act_lp[0])
            lp_fix_act = float(act_lp[1])
            lp_keep_cls = float(syl_lp[0])

            scores: List[float] = []
            for cand in cands:
                c_low = normalize_nfc(cand.text.lower())
                sid = self.syl_to_id.get(c_low, -1)
                if c_low == orig_low:
                    neural_lp = max(lp_keep_cls, float(syl_lp[sid]) if sid > 0 else -12.0)
                    neural_lp += 0.35 * lp_keep_act + self.keep_gate_bias
                else:
                    neural_lp = (float(syl_lp[sid]) + 0.35 * lp_fix_act) if sid > 0 else -12.0
                scores.append(self.alpha_neural * neural_lp + self.beta_channel * cand.channel_log_prob)

            best_idx = max(range(len(scores)), key=lambda k: scores[k])
            max_sc = scores[best_idx]
            exps = [math.exp(max(s - max_sc, -30.0)) for s in scores]
            conf = exps[best_idx] / (sum(exps) or 1.0)
            chosen.append(cands[best_idx])
            confidences.append(conf)

        return chosen, confidences


class GGUFLocalSLM:
    """Fast Local GGUF Runner (Sailor2-1B / Qwen3-0.6B / Qwen3-1.7B / SeaLLMs-1.5B) via llama-cpp-python."""

    def __init__(self, gguf_path: str | Path, n_gpu_layers: int = -1, n_ctx: int = 512) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise SystemExit(
                "Thiếu thư viện `llama-cpp-python` để chạy file .gguf!\n"
                "Cài bản CPU siêu nhanh: pip install llama-cpp-python\n"
                "Hoặc cài bản CUDA (RTX 4050) từ prebuilt wheel trên GitHub llama-cpp-python."
            ) from exc

        path = Path(gguf_path)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file GGUF: {path}")

        self.splitter = VietnameseWordSplitter()
        self.telex_pre = TelexKeystrokePreprocessor(lexicon=self.splitter.lexicon)
        self.llm = Llama(
            model_path=str(path),
            n_gpu_layers=n_gpu_layers,
            n_ctx=n_ctx,
            verbose=False,
        )

    def correct(self, text: str, max_tokens: int = 96) -> Tuple[str, float]:
        t0 = time.perf_counter()
        split_txt, _ = self.splitter.split_sentence(text.strip())
        clean_inp, _ = self.telex_pre.preprocess_sentence(split_txt)
        prompt = f"[SỬA] {clean_inp}\n[KQ] "
        out = self.llm(
            prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            stop=["\n", "[SỬA]"],
            echo=False,
        )
        ans = out["choices"][0]["text"].strip()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return ans, dt_ms


class HFLocalSLM:
    """Direct PyTorch/Transformers runner for merged FP16/BF16 checkpoints on RTX 4050."""

    def __init__(self, model_dir: str | Path) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=dtype if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True,
        )
        self.model.eval()

    def correct(self, text: str, max_tokens: int = 96) -> Tuple[str, float]:
        torch = self.torch
        t0 = time.perf_counter()
        prompt = f"[SỬA] {text.strip()}\n[KQ] "
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            gen = self.model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        ans = self.tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ans = ans.splitlines()[0].strip() if ans else text
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return ans, dt_ms


class TwoStageCascadeRunner:
    """Full NCKH Hybrid Cascade: Fast ONNX ViRestore (<12ms) + Smart GGUF SLM Fallback."""

    def __init__(self, onnx_ckpt: str | Path, gguf_model: str | Path, tau: float = 0.62, n_gpu_layers: int = -1):
        self.gen = VietnameseCandidateGenerator()
        self.fast_norm = ViTelexNormalizer(
            candidate_generator=self.gen,
            scorer=ONNXViRestoreScorer(onnx_ckpt),
        )
        self.smart_slm = GGUFLocalSLM(gguf_model, n_gpu_layers=n_gpu_layers)
        self.tau = tau

    def correct(self, text: str) -> Tuple[str, float, str]:
        res = self.fast_norm.normalize(text, mode="preserve")
        if res.mean_confidence >= self.tau:
            return res.normalized, res.latency_ms, f"FAST_ONNX (conf={res.mean_confidence:.2f})"
        ans, slm_ms = self.smart_slm.correct(text)
        return ans, res.latency_ms + slm_ms, f"SMART_GGUF (fast_conf={res.mean_confidence:.2f} < {self.tau})"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Run Kaggle/Colab-trained Vietnamese SLM locally on PC")
    parser.add_argument("--backend", choices=["onnx", "gguf", "hf", "cascade"], required=True)
    parser.add_argument("--ckpt", type=Path, default=None, help="ONNX checkpoint directory (for onnx/cascade)")
    parser.add_argument("--model", type=Path, default=None, help="GGUF file or HF merged directory (for gguf/hf/cascade)")
    parser.add_argument("--n-gpu-layers", type=int, default=-1, help="GPU layers for GGUF (-1 = full GPU, 0 = CPU)")
    parser.add_argument("--tau", type=float, default=0.62, help="Cascade confidence threshold")
    parser.add_argument("--text", type=str, default=None, help="Single sentence to restore")
    parser.add_argument("--interactive", action="store_true", help="Interactive typing loop")
    args = parser.parse_args()

    if args.backend == "onnx":
        if not args.ckpt:
            raise SystemExit("Cần truyền --ckpt checkpoints/visobert-virestore-onnx")
        gen = VietnameseCandidateGenerator()
        norm = ViTelexNormalizer(candidate_generator=gen, scorer=ONNXViRestoreScorer(args.ckpt))
        run_fn = lambda s: (lambda r: (r.normalized, r.latency_ms, f"ONNX_INT8 (conf={r.mean_confidence:.2f})"))(
            norm.normalize(s, mode="preserve")
        )
    elif args.backend == "gguf":
        if not args.model:
            raise SystemExit("Cần truyền --model checkpoints/vitelex_slm_q4_k_m.gguf")
        slm = GGUFLocalSLM(args.model, n_gpu_layers=args.n_gpu_layers)
        run_fn = lambda s: (*slm.correct(s), "GGUF_SLM")
    elif args.backend == "hf":
        if not args.model:
            raise SystemExit("Cần truyền --model checkpoints/merged_fp16")
        slm = HFLocalSLM(args.model)
        run_fn = lambda s: (*slm.correct(s), "HF_SLM")
    else:
        if not args.ckpt or not args.model:
            raise SystemExit("Chế độ cascade cần cả --ckpt (ONNX) và --model (GGUF)")
        cascade = TwoStageCascadeRunner(args.ckpt, args.model, tau=args.tau, n_gpu_layers=args.n_gpu_layers)
        run_fn = cascade.correct

    if args.text:
        out, ms, tag = run_fn(args.text)
        print(f"IN  : {args.text}")
        print(f"OUT : {out}   [{ms:.2f} ms | {tag}]")
        return

    if args.interactive:
        print(f"ViTelex Local Runner ({args.backend.upper()}) — Gõ 'exit' để thoát.")
        while True:
            try:
                line = input("\nNhập câu> ").strip()
            except EOFError:
                break
            if not line or line.lower() in ("exit", "quit"):
                break
            out, ms, tag = run_fn(line)
            print(f"Sửa [{ms:.2f} ms | {tag}]: {out}")
        return

    print(f"\n=== Local Demo ({args.backend.upper()}) ===\n")
    for s in DEMO_SENTENCES:
        out, ms, tag = run_fn(s)
        print(f"IN  : {s}\nOUT : {out}   [{ms:.2f} ms | {tag}]\n")


if __name__ == "__main__":
    main()

"""Shared Local AI Background Daemon for ViTelex Grammarly Suite (Extension + Windows Overlay).

Loads `Sailor2-1B GGUF` (or fast phonological fallback) ONCE into GPU/RAM and serves
low-latency (~200-450ms), thread-safe suggestions, word-level diffs, and instant post-edit
learning (`UserStyleMemory` + `continual_lora_buffer.jsonl`) over `http://127.0.0.1:8765`.

Usage:
    py -3.11 scripts/grammarly_daemon.py --gguf checkpoints/sailor2_1b_preserve_q4_k_m.gguf
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib import request as urlrequest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.personalized_normalizer import PersonalizedDialogueSLM
from src.user_style_memory import UserStyleMemory
from src.vietnamese_phonology import normalize_nfc

_CODE_PATTERNS = re.compile(
    r"^\s*(https?://|www\.|[A-Za-z]:\\|git\s+|npm\s+|pip\s+|py\s+-|python\s+|cd\s+|"
    r"def\s+\w+\s*\(|class\s+\w+|function\s+\w+|const\s+\w+\s*=|let\s+\w+\s*=|"
    r"import\s+[\w\{\*]|from\s+[\w\.]+\s+import|SELECT\s+.+\s+FROM|#include\s*<)",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(\n+|(?<=[\.\!\?])\s+)")


def looks_like_code_or_url(text: str) -> bool:
    """Skip code snippets, shell commands, file paths, and bare URLs automatically."""
    s = text.strip()
    if not s or len(s) < 2:
        return True
    if " " not in s and ("/" in s or "\\" in s or "@" in s or "." in s):
        return True
    if _CODE_PATTERNS.search(s):
        return True
    # Heavy code punctuation density ({, }, =>, ==, ; at line end)
    code_hits = sum(s.count(tok) for tok in ("{", "}", "=>", "==", "!=", "();", "</"))
    if code_hits >= 2 or (s.endswith(";") and ("=" in s or "(" in s)):
        return True
    return False


def compute_word_diffs(original: str, corrected: str) -> List[Dict[str, str]]:
    """Compute compact word-level diff spans for Grammarly-style red/green UI rendering."""
    orig_words = original.strip().split()
    corr_words = corrected.strip().split()
    matcher = difflib.SequenceMatcher(a=orig_words, b=corr_words)
    spans: List[Dict[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            spans.append({"op": "equal", "text": " ".join(orig_words[i1:i2])})
        elif tag == "replace":
            spans.append({
                "op": "replace",
                "old": " ".join(orig_words[i1:i2]),
                "new": " ".join(corr_words[j1:j2]),
            })
        elif tag == "delete":
            spans.append({"op": "delete", "old": " ".join(orig_words[i1:i2]), "new": ""})
        elif tag == "insert":
            spans.append({"op": "insert", "old": "", "new": " ".join(corr_words[j1:j2])})
    return spans


class GrammarlyDaemonState:
    """Thread-safe state shared across Browser Extension and Windows Floating Overlay."""

    def __init__(
        self,
        engine: PersonalizedDialogueSLM,
        model_label: str,
        ollama_model: str = "",
        ollama_url: str = "http://127.0.0.1:11434",
    ) -> None:
        self.engine = engine
        self.model_label = model_label
        self.ollama_model = ollama_model.strip()
        self.ollama_url = ollama_url.rstrip("/")
        self.lock = threading.Lock()
        self.paused: bool = False
        self.default_contact: str = "ban_than"
        self._cache: "OrderedDict[Tuple[str, str, Tuple[str, ...]], Dict[str, Any]]" = OrderedDict()
        self._max_cache = 96

    def _verify_semantic_plausibility_ollama(self, raw_text: str, suggestion: str) -> bool:
        """Optional local Ollama Instruct-LLM semantic plausibility judge (`--ollama-model qwen2.5:1.5b`)."""
        if not self.ollama_model or raw_text.strip() == suggestion.strip():
            return True
        prompt = (
            "Bạn là bộ kiểm định sửa lỗi chính tả song ngữ Việt-Anh.\n"
            f"Gốc: {raw_text}\nĐề xuất: {suggestion}\n"
            "Nếu câu Đề xuất hợp nghĩa tự nhiên và KHÔNG phá hỏng từ tiếng Anh thành tiếng Việt vô nghĩa, trả lời YES. "
            "Nếu sửa sai hoặc vô nghĩa, trả lời NO. Chỉ trả lời 1 từ YES hoặc NO:"
        )
        body = json.dumps({
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 4},
        }).encode("utf-8")
        req = urlrequest.Request(
            f"{self.ollama_url}/api/generate",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlrequest.urlopen(req, timeout=2.5) as resp:
                out = json.loads(resp.read().decode("utf-8"))
                ans = str(out.get("response", "")).strip().upper()
                return not ans.startswith("NO")
        except Exception:
            return True

    def clear_cache(self) -> None:
        self._cache.clear()

    def suggest(
        self,
        raw_text: str,
        contact_id: Optional[str] = None,
        external_context: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        cid = (contact_id or self.default_contact or "ban_than").strip() or "ban_than"
        norm_raw = normalize_nfc(raw_text)
        stripped = norm_raw.strip()

        if self.paused or not stripped or looks_like_code_or_url(stripped):
            return {
                "ok": True,
                "paused": self.paused,
                "skipped": True,
                "raw_text": norm_raw,
                "suggestion": norm_raw,
                "has_changes": False,
                "diffs": [],
                "applied_notes": [],
                "latency_ms": 0.0,
                "contact_id": cid,
            }

        ctx_tuple: Tuple[str, ...] = tuple(str(x).strip() for x in (external_context or []) if str(x).strip())[-5:]
        cache_key = (cid, stripped, ctx_tuple)

        with self.lock:
            if cache_key in self._cache:
                cached = dict(self._cache[cache_key])
                cached["cached"] = True
                return cached

            t0 = time.perf_counter()
            lead_ws = norm_raw[: len(norm_raw) - len(norm_raw.lstrip())]
            tail_ws = norm_raw[len(norm_raw.rstrip()) :]

            # Split multi-sentence / multi-line text safely so GGUF max_tokens=96 never truncates
            chunks = _SENT_SPLIT_RE.split(stripped)
            out_chunks: List[str] = []
            all_notes: List[str] = []
            ext_ctx_list = list(ctx_tuple) if ctx_tuple else None

            for idx, chunk in enumerate(chunks):
                if idx % 2 == 1:
                    out_chunks.append(chunk)
                    continue
                sub = chunk.strip()
                if not sub or looks_like_code_or_url(sub):
                    out_chunks.append(chunk)
                    continue
                res = self.engine.suggest(sub, contact_id=cid, external_context=ext_ctx_list)
                out_chunks.append(res.final_output)
                all_notes.extend(res.applied_notes)

            rebuilt_core = "".join(out_chunks).strip()
            if rebuilt_core != stripped and not self._verify_semantic_plausibility_ollama(stripped, rebuilt_core):
                rebuilt_core = stripped
                all_notes.append("Ollama Verifier: từ chối đề xuất không hợp nghĩa")
            final_full = f"{lead_ws}{rebuilt_core}{tail_ws}"
            has_changes = rebuilt_core != stripped
            diffs = compute_word_diffs(stripped, rebuilt_core) if has_changes else []
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            payload: Dict[str, Any] = {
                "ok": True,
                "paused": False,
                "skipped": False,
                "raw_text": norm_raw,
                "suggestion": final_full,
                "suggestion_core": rebuilt_core,
                "has_changes": has_changes,
                "change_count": sum(1 for d in diffs if d["op"] != "equal"),
                "diffs": diffs,
                "applied_notes": all_notes[:8],
                "latency_ms": dt_ms,
                "contact_id": cid,
            }
            self._cache[cache_key] = payload
            if len(self._cache) > self._max_cache:
                self._cache.popitem(last=False)
            return payload

    def commit_feedback(
        self,
        raw_text: str,
        ai_suggestion: str,
        user_final: str,
        contact_id: Optional[str] = None,
        external_context: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        cid = (contact_id or self.default_contact or "ban_than").strip() or "ban_than"
        ctx_list = [str(x).strip() for x in (external_context or []) if str(x).strip()][-5:] or None
        with self.lock:
            updates = self.engine.commit_user_turn(
                raw_input=raw_text.strip(),
                ai_suggestion=ai_suggestion.strip(),
                user_final_text=user_final.strip(),
                contact_id=cid,
                external_context=ctx_list,
                persist=True,
            )
            self.clear_cache()
            return {
                "ok": True,
                "contact_id": cid,
                "learned": [
                    {
                        "rule_type": u.rule_type,
                        "source": u.source_span,
                        "target": u.learned_target,
                        "description": u.description,
                    }
                    for u in updates
                ],
                "memory_summary": json.dumps(self.engine.style_memory.summary_dict(cid), ensure_ascii=False, indent=2),
            }


def create_server(state: GrammarlyDaemonState, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Private-Network", "true")

        def _json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors_headers()
            self.end_headers()

        def do_GET(self) -> None:
            if self.path.startswith("/api/health"):
                contacts = sorted(
                    set(["ban_than", "giang_vien", "cong_viec"] + list(state.engine.style_memory.contact_profiles.keys()))
                )
                return self._json({
                    "ok": True,
                    "model": state.model_label,
                    "paused": state.paused,
                    "default_contact": state.default_contact,
                    "contacts": contacts,
                })
            if self.path.startswith("/api/memory"):
                summary_str = json.dumps(
                    state.engine.style_memory.summary_dict(state.default_contact),
                    ensure_ascii=False,
                    indent=2,
                )
                return self._json({
                    "ok": True,
                    "summary": summary_str,
                })
            return self._json({"ok": False, "error": "Not found"}, status=404)

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            except Exception as exc:
                return self._json({"ok": False, "error": f"Invalid JSON: {exc}"}, status=400)

            if self.path == "/api/suggest":
                res = state.suggest(
                    raw_text=str(data.get("text", "")),
                    contact_id=data.get("contact_id"),
                    external_context=data.get("external_context"),
                )
                return self._json(res)

            if self.path == "/api/commit":
                res = state.commit_feedback(
                    raw_text=str(data.get("raw_text", "")),
                    ai_suggestion=str(data.get("ai_suggestion", "")),
                    user_final=str(data.get("user_final", "")),
                    contact_id=data.get("contact_id"),
                    external_context=data.get("external_context"),
                )
                return self._json(res)

            if self.path == "/api/settings":
                if "paused" in data:
                    state.paused = bool(data["paused"])
                if "default_contact" in data and str(data["default_contact"]).strip():
                    state.default_contact = str(data["default_contact"]).strip()
                    state.engine.style_memory.ensure_contact(state.default_contact)
                return self._json({
                    "ok": True,
                    "paused": state.paused,
                    "default_contact": state.default_contact,
                })

            return self._json({"ok": False, "error": "Unknown endpoint"}, status=404)

    return ThreadingHTTPServer((host, port), Handler)


def build_engine(gguf_path: Optional[str]) -> Tuple[PersonalizedDialogueSLM, str]:
    default_gguf = ROOT / "checkpoints" / "sailor2_1b_preserve_q4_k_m.gguf"
    chosen = Path(gguf_path) if gguf_path else (default_gguf if default_gguf.exists() else None)
    if chosen and chosen.exists():
        print(f"[Daemon] Đang nạp mô hình GGUF lên GPU: {chosen} ...")
        eng = PersonalizedDialogueSLM.from_gguf(chosen)
        return eng, chosen.name
    print("[Daemon] Không tìm thấy file GGUF, chạy ở chế độ Phonological Fallback siêu nhẹ.")
    return PersonalizedDialogueSLM(), "ViTelex-FastFallback"


def main() -> None:
    parser = argparse.ArgumentParser(description="ViTelex Grammarly Local AI Daemon")
    parser.add_argument("--gguf", type=str, default="", help="Path to GGUF model")
    parser.add_argument("--ollama-model", type=str, default="", help="Optional Ollama model name for semantic plausibility verification (e.g. qwen2.5:1.5b)")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    eng, label = build_engine(args.gguf or None)
    state = GrammarlyDaemonState(eng, model_label=label, ollama_model=args.ollama_model)
    server = create_server(state, host=args.host, port=args.port)
    print(f"[Daemon] Sẵn sàng tại http://{args.host}:{args.port} (Model: {label})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Daemon] Đã dừng server.")


if __name__ == "__main__":
    main()

"""Interactive Post-Edit & Continual Style Learning CLI Studio (ViTelex-SLM v2).

Allows you to:
1. Chat within a multi-turn conversation window (with 'ban_than', 'giang_vien', or any contact).
2. Type noisy Vietnamese -> see AI's context- & style-aware correction immediately.
3. Press Enter to accept OR edit the AI's output right there -> AI learns your edit INSTANTLY
   (< 1 ms via Online Passive-Aggressive UserStyleMemory) AND saves it to the Continual LoRA buffer!

Usage:
    py -3.11 scripts/interactive_v2_studio.py --gguf checkpoints/sailor2_1b_preserve_q4_k_m.gguf
    py -3.11 scripts/interactive_v2_studio.py --stat   # Fast zero-GGUF test mode
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.personalized_normalizer import PersonalizedDialogueSLM
from src.user_style_memory import UserStyleMemory

HELP_BANNER = """
================================================================================
  ViTelex-SLM v2 — Interactive Post-Edit & Personal Style Learning Studio
================================================================================
Các lệnh điều khiển nhanh:
  /chat <tên>       : Đổi người đang nhắn tin (VD: /chat ban_than, /chat giang_vien, /chat crush)
  /partner <câu>    : Giả lập tin nhắn đối phương vừa gửi tới (đưa vào cửa sổ ngữ cảnh 5 lượt)
  /context          : Xem cửa sổ hội thoại hiện tại
  /memory           : Xem toàn bộ văn phong & từ vựng AI đã học được từ bạn
  /exit             : Thoát chương trình
--------------------------------------------------------------------------------
Cách dạy AI trực tiếp:
  1. Gõ câu nháp không dấu / sai phím / viết tắt của bạn.
  2. AI hiện câu gợi ý đã sửa.
  3. Bấm [Enter] nếu ưng ý, HOẶC gõ lại câu theo đúng ý bạn -> AI sẽ HỌC NGAY LẬP TỨC!
================================================================================
"""


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="ViTelex-SLM v2 Interactive Post-Edit Studio")
    parser.add_argument(
        "--gguf",
        type=Path,
        default=Path("checkpoints/sailor2_1b_preserve_q4_k_m.gguf"),
        help="Path to trained GGUF model.",
    )
    parser.add_argument("--stat", action="store_true", help="Use fast statistical base instead of GGUF.")
    parser.add_argument(
        "--memory-file",
        type=Path,
        default=Path("data/user_memory/user_style_memory.json"),
    )
    parser.add_argument("--contact", type=str, default="ban_than")
    args = parser.parse_args()

    memory = UserStyleMemory(storage_path=args.memory_file)
    if not args.stat and args.gguf.exists():
        print(f"[Init] Đang nạp mô hình GGUF: {args.gguf} ...")
        engine = PersonalizedDialogueSLM.from_gguf(args.gguf, style_memory=memory)
    else:
        if not args.stat:
            print(f"[Lưu ý] Không thấy {args.gguf}, chuyển sang bộ lõi nhanh mặc định.")
        engine = PersonalizedDialogueSLM(style_memory=memory)

    contact = args.contact
    memory.ensure_contact(contact)
    print(HELP_BANNER)
    print(f"Đang mở khung chat với: [{contact}]")

    while True:
        try:
            raw = input(f"\n[{contact}] Nhập câu nháp> ").strip()
        except EOFError:
            break

        if not raw:
            continue
        if raw.lower() in ("/exit", "exit", "quit"):
            break

        if raw.startswith("/chat "):
            contact = raw[6:].strip() or "ban_than"
            memory.ensure_contact(contact)
            print(f"-> Đã chuyển sang khung chat với: [{contact}]")
            continue

        if raw.startswith("/partner "):
            msg = raw[9:].strip()
            if msg:
                engine.add_partner_turn(contact, msg)
                print(f"  [Đối phương]: {msg}")
            continue

        if raw == "/context":
            turns = engine.get_recent_turns(contact)
            print("  Cửa sổ hội thoại gần nhất:", turns if turns else "(Trống)")
            continue

        if raw == "/memory":
            print(json.dumps(memory.summary_dict(contact), ensure_ascii=False, indent=2))
            continue

        res = engine.suggest(raw, contact_id=contact)
        print(f"  Gợi ý AI ({res.latency_ms:.1f} ms): {res.final_output}")
        if res.base_slm_output != res.final_output:
            print(f"    (Bản gốc SLM chưa cá nhân hóa: {res.base_slm_output})")
        for note in res.applied_notes:
            print(f"    * Áp dụng: {note}")

        try:
            edited = input("  Sửa lại (Enter = Đồng ý gửi, hoặc gõ câu đúng ý bạn để AI học)> ").strip()
        except EOFError:
            break

        final_sent = edited if edited else res.final_output
        updates = engine.commit_user_turn(
            raw_input=raw,
            ai_suggestion=res.final_output,
            user_final_text=final_sent,
            contact_id=contact,
        )

        if edited and edited != res.final_output:
            print(f"  [ĐÃ GỬI & HỌC MỚI]: {final_sent}")
            for u in updates:
                print(f"    + {u.description}")
        else:
            print(f"  [ĐÃ GỬI]: {final_sent}")


if __name__ == "__main__":
    main()

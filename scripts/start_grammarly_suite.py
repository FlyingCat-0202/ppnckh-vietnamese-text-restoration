"""One-Click Launcher for ViTelex Grammarly Suite (Local AI Daemon + Windows Floating Widget).

Starts `grammarly_daemon.py` once on `127.0.0.1:8765`, waits until the GGUF model is warm
on GPU, and opens the system-wide Grammarly floating widget (while simultaneously serving
the Chrome/Edge Extension!). Cleanly shuts down the daemon on exit.

Usage:
    py -3.11 scripts/start_grammarly_suite.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib import request as urlrequest

ROOT = Path(__file__).resolve().parents[1]


def is_daemon_up(url: str) -> bool:
    try:
        with urlrequest.urlopen(f"{url.rstrip('/')}/api/health", timeout=1.2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("ok"))
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Start ViTelex Grammarly Daemon + Windows Widget")
    parser.add_argument("--gguf", type=str, default="", help="Optional path to GGUF model")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--daemon-only", action="store_true", help="Only run background AI server (for Browser Extension)")
    parser.add_argument("--skip-browsers", action="store_true", help="Disable desktop widget inside browser windows")
    parser.add_argument("--no-pill", action="store_true", help="Hide the small corner status pill; only pop up the suggestion card when needed")
    args = parser.parse_args()

    daemon_url = f"http://127.0.0.1:{args.port}"
    daemon_proc = None

    if is_daemon_up(daemon_url):
        print(f"[Suite] Local AI Daemon đã chạy sẵn tại {daemon_url}.")
    else:
        cmd = [sys.executable, str(ROOT / "scripts" / "grammarly_daemon.py"), "--port", str(args.port)]
        if args.gguf:
            cmd.extend(["--gguf", args.gguf])
        print("[Suite] Đang khởi động Local AI Daemon & nạp mô hình GGUF lên GPU...")
        daemon_proc = subprocess.Popen(cmd, cwd=str(ROOT))

        for _ in range(90):
            if daemon_proc.poll() is not None:
                print("[Suite] Lỗi: Daemon dừng bất ngờ.")
                sys.exit(1)
            if is_daemon_up(daemon_url):
                break
            time.sleep(0.4)
        else:
            print("[Suite] Hết thời gian chờ Daemon khởi động.")
            daemon_proc.terminate()
            sys.exit(1)

    print(f"[Suite] ✓ Local AI Server sẵn sàng tại {daemon_url}!")
    print(f"[Suite] → Chrome/Edge Extension thư mục: {ROOT / 'browser_extension'}")

    if args.daemon_only:
        print("[Suite] Đang chạy chế độ --daemon-only (Nhấn Ctrl+C để dừng).")
        try:
            if daemon_proc:
                daemon_proc.wait()
            else:
                while True:
                    time.sleep(2.0)
        except KeyboardInterrupt:
            pass
    else:
        widget_cmd = [sys.executable, str(ROOT / "scripts" / "windows_grammarly_widget.py"), "--daemon", daemon_url]
        if args.skip_browsers:
            widget_cmd.append("--skip-browsers")
        if args.no_pill:
            widget_cmd.append("--no-pill")
        try:
            subprocess.run(widget_cmd, cwd=str(ROOT), check=False)
        except KeyboardInterrupt:
            pass

    if daemon_proc and daemon_proc.poll() is None:
        print("[Suite] Đang đóng Local AI Daemon...")
        daemon_proc.terminate()


if __name__ == "__main__":
    main()

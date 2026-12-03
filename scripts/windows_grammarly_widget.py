"""Windows System-Wide Grammarly Floating Widget for ViTelex-SLM v2.

Works across ALL Windows desktop apps (Zalo PC, Telegram Desktop, Notepad, Word, Sticky Notes, etc.):
- Per-Monitor DPI aware crisp floating badge & Grammarly-style red/emerald diff card (`tkinter`).
- Non-activating overlay (`WS_EX_NOACTIVATE`) so typing focus NEVER jumps out of your chat window.
- Reads live text from any focused control (both UniKey ON & UniKey OFF) via `.NET UIAutomationClient`
  with a `WH_KEYBOARD_LL` Unicode (`VK_PACKET`) shadow-buffer fallback.
- Auto-triggers ~600ms after you pause typing; `Tab` or `Alt+S` accepts in-place; `✏️ Sửa & Dạy AI`
  lets you edit the suggestion and teaches `UserStyleMemory` in `< 1 ms`.
- Automatically stays quiet inside IDEs & terminals (`Code`, `WindowsTerminal`, `powershell`, `cmd`, `pycharm64`).

Usage:
    py -3.11 scripts/windows_grammarly_widget.py
"""

from __future__ import annotations

import argparse
import base64
import ctypes
from ctypes import wintypes
import json
import queue
import subprocess
import threading
import time
import tkinter as tk
from urllib import request as urlrequest
from typing import Any, Dict, List, Optional, Tuple

# 1. Enable Per-Monitor DPI Awareness BEFORE creating any Window
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

# 64-bit safe Win32 signatures
LRESULT = ctypes.c_ssize_t
HHOOK = ctypes.c_void_p
ULONG_PTR = ctypes.c_size_t

WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104
VK_BACK = 0x08
VK_TAB = 0x09
VK_RETURN = 0x0D
VK_ESCAPE = 0x1B
VK_DELETE = 0x2E
VK_CONTROL = 0x11
VK_MENU = 0x12  # Alt
VK_PACKET = 0xE7
VK_A = 0x41
VK_S = 0x53
VK_V = 0x56
VK_X = 0x58
LLKHF_INJECTED = 0x00000010

GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_TOPMOST = 0x00000008


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
user32.SetWindowsHookExW.restype = HHOOK
user32.CallNextHookEx.argtypes = [HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
user32.CallNextHookEx.restype = LRESULT
user32.UnhookWindowsHookEx.argtypes = [HHOOK]
user32.UnhookWindowsHookEx.restype = wintypes.BOOL
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.GetForegroundWindow.argtypes = []
user32.GetForegroundWindow.restype = wintypes.HWND
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.SetForegroundWindow.restype = wintypes.BOOL
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowRect.restype = wintypes.BOOL

# SendInput structures for reliable Ctrl+A / Ctrl+V injection
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("pad", ctypes.c_byte * 32)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT


def send_ctrl_chord(vk_char: int) -> None:
    """Synthesize Ctrl + <key> cleanly via Win32 SendInput."""
    seq = [
        (VK_CONTROL, 0),
        (vk_char, 0),
        (vk_char, KEYEVENTF_KEYUP),
        (VK_CONTROL, KEYEVENTF_KEYUP),
    ]
    arr = (INPUT * len(seq))()
    for i, (vk, flags) in enumerate(seq):
        arr[i].type = INPUT_KEYBOARD
        arr[i].u.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0)
    user32.SendInput(len(seq), arr, ctypes.sizeof(INPUT))


IDE_AND_TERMINAL_PROCESSES = {
    "code", "devenv", "pycharm64", "idea64", "clion64", "webstorm64",
    "windowsterminal", "powershell", "pwsh", "cmd", "mintty", "nvim", "vim",
}
BROWSER_PROCESSES = {"chrome", "msedge", "brave", "coccoc", "firefox", "opera"}

# Persistent .NET UIAutomation helper script (runs in background PowerShell, answers in ~5ms)
_PS_UIA_SCRIPT = r"""
[Console]::InputEncoding  = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes

while ($null -ne ($line = [Console]::In.ReadLine())) {
  if ($line -eq "QUIT") { break }
  try {
    $el = [System.Windows.Automation.AutomationElement]::FocusedElement
    if ($null -eq $el) {
      Write-Output '{"ok":false}'
      continue
    }
    $cur = $el.Current
    $procName = ""
    try {
      $p = [System.Diagnostics.Process]::GetProcessById($cur.ProcessId)
      $procName = $p.ProcessName
    } catch {}

    $ctype = $cur.ControlType.ProgrammaticName
    $isPwd = [bool]$cur.IsPassword
    $rect = $cur.BoundingRectangle
    $rArr = @(0, 0, 0, 0)
    if (-not [double]::IsInfinity($rect.Left) -and $rect.Width -gt 0) {
      $rArr = @([int]$rect.Left, [int]$rect.Top, [int]$rect.Right, [int]$rect.Bottom)
    }

    $text = ""
    $hasPattern = $false
    $vpObj = $null
    $tpObj = $null
    if (-not $isPwd) {
      if ($el.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$vpObj)) {
        $text = $vpObj.Current.Value
        $hasPattern = $true
      } elseif ($el.TryGetCurrentPattern([System.Windows.Automation.TextPattern]::Pattern, [ref]$tpObj)) {
        $text = $tpObj.DocumentRange.GetText(600)
        $hasPattern = $true
      }
    }

    $out = @{
      ok = $true
      has_pattern = $hasPattern
      process = $procName
      control = $ctype
      is_password = $isPwd
      rect = $rArr
      text = if ($null -ne $text) { [string]$text } else { "" }
    } | ConvertTo-Json -Compress
    Write-Output $out
  } catch {
    Write-Output '{"ok":false}'
  }
}
"""


class UIAutomationBridge:
    """Fast persistent `.NET UIAutomationClient` reader for focused Windows controls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        encoded = base64.b64encode(_PS_UIA_SCRIPT.encode("utf-16le")).decode("ascii")
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        self._proc = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creation_flags,
        )

    def read_focused(self) -> Dict[str, Any]:
        with self._lock:
            if self._proc.poll() is not None or not self._proc.stdin or not self._proc.stdout:
                return {"ok": False}
            try:
                self._proc.stdin.write("READ\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline().strip()
                return json.loads(line) if line else {"ok": False}
            except Exception:
                return {"ok": False}

    def close(self) -> None:
        try:
            if self._proc.poll() is None and self._proc.stdin:
                self._proc.stdin.write("QUIT\n")
                self._proc.stdin.flush()
                self._proc.terminate()
        except Exception:
            pass


def call_daemon(daemon_url: str, path: str, method: str = "GET", payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    url = f"{daemon_url.rstrip('/')}{path}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urlrequest.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urlrequest.urlopen(req, timeout=7.5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "offline": True, "error": str(exc)}


class WindowsGrammarlyOverlay:
    """Grammarly-style Floating Pill + Suggestion Diff Card for Windows Desktop."""

    def __init__(
        self,
        daemon_url: str = "http://127.0.0.1:8765",
        debounce_ms: int = 650,
        skip_browsers: bool = False,
        show_pill: bool = True,
    ) -> None:
        self.daemon_url = daemon_url
        self.debounce_ms = debounce_ms
        self.skip_browsers = skip_browsers
        self.pill_hidden = not show_pill
        self.paused = False
        self.contact_id = "ban_than"

        self.uia = UIAutomationBridge()
        self.event_q: "queue.Queue[Tuple[str, Any]]" = queue.Queue()

        self.last_target_hwnd: int = 0
        self.last_checked_text: str = ""
        self.dismissed_text: str = ""
        self.current_suggestion: Optional[Dict[str, Any]] = None
        self.card_visible: bool = False
        self.edit_modal_open: bool = False
        self.shadow_buffer: List[str] = []
        self._select_all_armed: bool = False
        self._uia_verified_hwnds: set[int] = set()
        self._debounce_after_id: Optional[str] = None
        self._req_seq: int = 0

        # Build Tk root (hidden) + floating pill + floating card
        self.root = tk.Tk()
        self.root.withdraw()

        self._build_pill_window()
        self._build_card_window()
        self._build_toast_window()

        self.root.after(120, self._apply_noactivate_styles)
        self.root.after(60, self._poll_events)
        self.root.after(400, self._track_foreground_window)

        self._hook_thread = threading.Thread(target=self._run_keyboard_hook, daemon=True)
        self._hook_thread.start()

    def _make_noactivate(self, win: tk.Toplevel) -> int:
        win.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(win.winfo_id()) or win.winfo_id()
        ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex_style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST)
        return hwnd

    def _apply_noactivate_styles(self) -> None:
        self.pill_hwnd = self._make_noactivate(self.pill_win)
        self.card_hwnd = self._make_noactivate(self.card_win)
        self.toast_hwnd = self._make_noactivate(self.toast_win)
        self._own_hwnds = {self.pill_hwnd, self.card_hwnd, self.toast_hwnd, self.pill_win.winfo_id(), self.card_win.winfo_id()}

    def _build_pill_window(self) -> None:
        self.pill_win = tk.Toplevel(self.root)
        self.pill_win.overrideredirect(True)
        self.pill_win.attributes("-topmost", True)
        self.pill_win.configure(bg="#0f766e")

        # Dock quietly at Top-Right edge (away from ALL bottom chat inputs!) — NEVER auto-teleports
        sw = self.root.winfo_screenwidth()
        self.pill_win.geometry(f"+{sw - 148}+68")
        if self.pill_hidden:
            self.pill_win.withdraw()

        frame = tk.Frame(self.pill_win, bg="#ffffff", highlightthickness=1, highlightbackground="#cbd5e1", padx=8, pady=3)
        frame.pack(fill="both", expand=True)

        self.pill_dot = tk.Label(frame, text="●", fg="#15c39a", bg="#ffffff", font=("Segoe UI", 9, "bold"))
        self.pill_dot.pack(side="left")

        self.pill_label = tk.Label(
            frame,
            text="ViTelex AI",
            fg="#0f172a",
            bg="#ffffff",
            font=("Segoe UI", 8, "bold"),
            padx=4,
            cursor="fleur",
        )
        self.pill_label.pack(side="left")

        self.pill_hide_btn = tk.Label(
            frame,
            text="×",
            fg="#94a3b8",
            bg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padx=2,
            cursor="hand2",
        )
        self.pill_hide_btn.pack(side="left")
        self.pill_hide_btn.bind("<Button-1>", lambda _e: self._hide_pill())

        # Dragging + Click + Right-click context menu
        for w in (frame, self.pill_dot, self.pill_label):
            w.bind("<ButtonPress-1>", self._on_pill_press)
            w.bind("<B1-Motion>", self._on_pill_drag)
            w.bind("<ButtonRelease-1>", self._on_pill_release)
            w.bind("<Button-3>", self._show_context_menu)

        self.ctx_menu = tk.Menu(self.root, tearoff=0, font=("Segoe UI", 9))
        self.ctx_menu.add_command(label="🔍 Kiểm tra ô đang gõ ngay (Alt+S)", command=lambda: self._trigger_check(force=True))
        self.ctx_menu.add_command(label="⏸ Tạm tắt / Bật lại", command=self._toggle_pause)
        self.ctx_menu.add_command(label="🙈 Ẩn nút nhỏ này (chỉ hiện thẻ khi có lỗi)", command=self._hide_pill)
        self.ctx_menu.add_separator()
        self.ctx_menu.add_command(label="💬 Văn phong: Bạn thân (ban_than)", command=lambda: self._set_contact("ban_than"))
        self.ctx_menu.add_command(label="🎓 Văn phong: Giảng viên (giang_vien)", command=lambda: self._set_contact("giang_vien"))
        self.ctx_menu.add_command(label="💼 Văn phong: Công việc (cong_viec)", command=lambda: self._set_contact("cong_viec"))
        self.ctx_menu.add_separator()
        self._skip_browser_var = tk.BooleanVar(value=self.skip_browsers)
        self.ctx_menu.add_checkbutton(
            label="Nhường trình duyệt cho Chrome Extension",
            variable=self._skip_browser_var,
            command=self._toggle_skip_browsers,
        )
        self.ctx_menu.add_separator()
        self.ctx_menu.add_command(label="❌ Thoát ViTelex Widget", command=self.quit)

    def _hide_pill(self) -> None:
        self.pill_hidden = True
        self.pill_win.withdraw()
        self.show_toast("🙈 Đã ẩn nút nhỏ (vẫn tự bật thẻ khi gõ sai • Alt+Shift+S để hiện lại)")

    def _toggle_pill_visibility(self) -> None:
        self.pill_hidden = not self.pill_hidden
        if self.pill_hidden:
            self.pill_win.withdraw()
        else:
            self.pill_win.deiconify()

    def _build_card_window(self) -> None:
        self.card_win = tk.Toplevel(self.root)
        self.card_win.overrideredirect(True)
        self.card_win.attributes("-topmost", True)
        self.card_win.withdraw()

        outer = tk.Frame(self.card_win, bg="#ffffff", highlightthickness=1, highlightbackground="#14b8a6", padx=12, pady=9)
        outer.pack(fill="both", expand=True)

        # Header (also draggable so user can move the card anytime!)
        hdr = tk.Frame(outer, bg="#ffffff", cursor="fleur")
        hdr.pack(fill="x", pady=(0, 6))

        logo = tk.Label(hdr, text=" V ", fg="#ffffff", bg="#11a683", font=("Segoe UI", 8, "bold"))
        logo.pack(side="left")

        title_lbl = tk.Label(hdr, text=" Gợi ý chuẩn hóa", fg="#0f766e", bg="#ffffff", font=("Segoe UI", 9, "bold"), cursor="fleur")
        title_lbl.pack(side="left")

        for w in (hdr, logo, title_lbl):
            w.bind("<ButtonPress-1>", self._on_card_press)
            w.bind("<B1-Motion>", self._on_card_drag)
            w.bind("<Button-3>", self._show_context_menu)

        self.card_contact_lbl = tk.Label(
            hdr, text="ban_than", fg="#0f766e", bg="#f0fdfa", font=("Segoe UI", 8, "bold"), padx=6, pady=1, cursor="hand2"
        )
        self.card_contact_lbl.pack(side="left", padx=6)
        self.card_contact_lbl.bind("<Button-1>", self._cycle_contact)

        close_btn = tk.Label(hdr, text="✕", fg="#64748b", bg="#ffffff", font=("Segoe UI", 10), cursor="hand2", padx=4)
        close_btn.pack(side="right")
        close_btn.bind("<Button-1>", lambda _e: self._dismiss_current())

        self.card_latency_lbl = tk.Label(hdr, text="", fg="#94a3b8", bg="#ffffff", font=("Segoe UI", 8))
        self.card_latency_lbl.pack(side="right", padx=4)

        # Rich Diff Text Area (auto-height 1..4 lines so short chat cards stay super compact)
        self.diff_text = tk.Text(
            outer,
            width=44,
            height=1,
            wrap="word",
            bg="#f8fafc",
            fg="#0f172a",
            font=("Segoe UI", 10),
            relief="flat",
            padx=8,
            pady=5,
            highlightthickness=1,
            highlightbackground="#e2e8f0",
        )
        self.diff_text.tag_configure("equal", foreground="#0f172a")
        self.diff_text.tag_configure("del", foreground="#be123c", background="#ffe4e6", overstrike=True)
        self.diff_text.tag_configure("ins", foreground="#065f46", background="#d1fae5", font=("Segoe UI", 10, "bold"))
        self.diff_text.configure(state="disabled")
        self.diff_text.pack(fill="x", pady=(0, 8))

        # Action Row
        btn_row = tk.Frame(outer, bg="#ffffff")
        btn_row.pack(fill="x")

        accept_btn = tk.Label(
            btn_row,
            text="✓ Chấp nhận (Tab)",
            fg="#ffffff",
            bg="#11a683",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
            cursor="hand2",
        )
        accept_btn.pack(side="left")
        accept_btn.bind("<Button-1>", lambda _e: self.accept_suggestion())

        edit_btn = tk.Label(
            btn_row,
            text="✏️ Sửa & Dạy AI",
            fg="#0f766e",
            bg="#f0fdfa",
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=4,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground="#99f6e4",
        )
        edit_btn.pack(side="left", padx=5)
        edit_btn.bind("<Button-1>", lambda _e: self.open_post_edit_dialog())

        dismiss_btn = tk.Label(btn_row, text="Bỏ qua", fg="#64748b", bg="#ffffff", font=("Segoe UI", 8), padx=5, cursor="hand2")
        dismiss_btn.pack(side="left")
        dismiss_btn.bind("<Button-1>", lambda _e: self._dismiss_current())

        pause_btn = tk.Label(btn_row, text="⏸ Tạm tắt", fg="#64748b", bg="#ffffff", font=("Segoe UI", 8), padx=4, cursor="hand2")
        pause_btn.pack(side="right")
        pause_btn.bind("<Button-1>", lambda _e: self._toggle_pause())

    def _on_card_press(self, event: tk.Event) -> None:
        self._card_drag = (event.x_root, event.y_root, self.card_win.winfo_x(), self.card_win.winfo_y())

    def _on_card_drag(self, event: tk.Event) -> None:
        sx, sy, wx, wy = self._card_drag
        self.card_win.geometry(f"+{wx + event.x_root - sx}+{wy + event.y_root - sy}")

    def _build_toast_window(self) -> None:
        self.toast_win = tk.Toplevel(self.root)
        self.toast_win.overrideredirect(True)
        self.toast_win.attributes("-topmost", True)
        self.toast_win.withdraw()
        self.toast_lbl = tk.Label(
            self.toast_win,
            text="",
            fg="#ecfdf5",
            bg="#065f46",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=7,
        )
        self.toast_lbl.pack()

    def show_toast(self, msg: str, duration_ms: int = 2400) -> None:
        self.toast_lbl.configure(text=msg)
        self.toast_win.update_idletasks()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        w = self.toast_win.winfo_reqwidth()
        self.toast_win.geometry(f"+{sw - w - 24}+{sh - 140}")
        self.toast_win.deiconify()
        self.root.after(duration_ms, self.toast_win.withdraw)

    # Pill Drag & Click
    def _on_pill_press(self, event: tk.Event) -> None:
        self._drag_start = (event.x_root, event.y_root, self.pill_win.winfo_x(), self.pill_win.winfo_y())
        self._dragged = False

    def _on_pill_drag(self, event: tk.Event) -> None:
        sx, sy, wx, wy = self._drag_start
        if abs(event.x_root - sx) > 4 or abs(event.y_root - sy) > 4:
            self._dragged = True
            self.pill_win.geometry(f"+{wx + event.x_root - sx}+{wy + event.y_root - sy}")

    def _on_pill_release(self, _event: tk.Event) -> None:
        if getattr(self, "_dragged", False):
            return
        if self.paused:
            self._toggle_pause()
        elif self.card_visible:
            self.hide_card()
        else:
            self._trigger_check(force=True)

    def _show_context_menu(self, event: tk.Event) -> None:
        try:
            self.ctx_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.ctx_menu.grab_release()

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        if self.paused:
            self._set_pill_status("paused", "Tạm tắt")
            self.hide_card()
            self.show_toast("⏸ Đã tạm tắt ViTelex Widget (bấm lại nút nổi để bật)")
        else:
            self._set_pill_status("idle", "ViTelex AI")
            self.show_toast("● Đã bật lại ViTelex Widget")

    def _toggle_skip_browsers(self) -> None:
        self.skip_browsers = bool(self._skip_browser_var.get())

    def _set_contact(self, cid: str) -> None:
        self.contact_id = cid
        self.last_checked_text = ""
        self.show_toast(f"💬 Đã chuyển văn phong sang: {cid}")

    def _cycle_contact(self, _event: Any = None) -> None:
        order = ["ban_than", "giang_vien", "cong_viec"]
        nxt = order[(order.index(self.contact_id) + 1) % len(order)] if self.contact_id in order else "ban_than"
        self._set_contact(nxt)
        self._trigger_check(force=True)

    def _set_pill_status(self, state: str, label: str) -> None:
        colors = {
            "idle": ("#15c39a", "#ffffff", "#0f172a"),
            "loading": ("#0ea5e9", "#f0f9ff", "#0369a1"),
            "fix": ("#e11d48", "#fff1f2", "#be123c"),
            "paused": ("#94a3b8", "#f1f5f9", "#64748b"),
            "offline": ("#f59e0b", "#fffbeb", "#b45309"),
        }
        dot_c, bg_c, fg_c = colors.get(state, colors["idle"])
        self.pill_dot.configure(fg=dot_c, bg=bg_c)
        self.pill_label.configure(text=label, fg=fg_c, bg=bg_c)
        self.pill_hide_btn.configure(bg=bg_c)
        self.pill_dot.master.configure(bg=bg_c)

    def _track_foreground_window(self) -> None:
        fg = user32.GetForegroundWindow()
        if fg and fg not in getattr(self, "_own_hwnds", set()) and not self.edit_modal_open:
            if self.last_target_hwnd and fg != self.last_target_hwnd:
                # Switched active window -> clear shadow keystrokes from previous window
                self.shadow_buffer.clear()
                self._select_all_armed = False
                self.hide_card()
            self.last_target_hwnd = fg
        self.root.after(350, self._track_foreground_window)

    # Low-Level Keyboard Hook Thread
    def _run_keyboard_hook(self) -> None:
        def low_level_proc(nCode: int, wParam: int, lParam: int) -> int:
            if nCode >= 0 and wParam in (WM_KEYDOWN, WM_SYSKEYDOWN):
                kb = ctypes.cast(lParam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                vk = kb.vkCode
                injected = bool(kb.flags & LLKHF_INJECTED)
                alt_down = bool(user32.GetAsyncKeyState(VK_MENU) & 0x8000)
                ctrl_down = bool(user32.GetAsyncKeyState(VK_CONTROL) & 0x8000)
                shift_down = bool(user32.GetAsyncKeyState(0x10) & 0x8000)

                # Alt+Shift+S: Show/Hide the mini corner dock pill anytime
                if alt_down and shift_down and not ctrl_down and vk == VK_S:
                    self.event_q.put(("TOGGLE_PILL", None))
                    return 1

                # Global Alt+S: Accept open suggestion OR force-check immediately
                if alt_down and not shift_down and not ctrl_down and vk == VK_S:
                    self.event_q.put(("ALT_S", None))
                    return 1

                # Tab accepts when suggestion card is visible (without stealing focus!)
                if self.card_visible and not self.edit_modal_open and not alt_down and not ctrl_down and vk == VK_TAB:
                    self.event_q.put(("TAB_ACCEPT", None))
                    return 1

                if self.card_visible and not self.edit_modal_open and vk == VK_ESCAPE:
                    self.event_q.put(("ESC_DISMISS", None))

                # Track Ctrl+A (Select All), Ctrl+X (Cut), Delete, Backspace, and real printable keys
                if not self.edit_modal_open and not injected:
                    if ctrl_down and not alt_down and vk == VK_A:
                        self.event_q.put(("SELECT_ALL", None))
                    elif ctrl_down and not alt_down and vk == VK_X:
                        self.event_q.put(("CLEAR_BUFFER", None))
                    elif vk == VK_RETURN:
                        self.event_q.put(("CLEAR_BUFFER", None))
                    elif vk == VK_DELETE:
                        self.event_q.put(("DELETE_KEY", None))
                    elif vk == VK_BACK:
                        self.event_q.put(("BACKSPACE", None))
                    elif not ctrl_down and not alt_down and (
                        vk == 32 or (48 <= vk <= 57) or (65 <= vk <= 90) or (186 <= vk <= 222)
                    ):
                        self.event_q.put(("TYPED_KEY", vk))
                elif not self.edit_modal_open and vk == VK_PACKET:
                    ch = chr(kb.scanCode) if kb.scanCode else ""
                    self.event_q.put(("TYPED_CHAR", ch))

            return user32.CallNextHookEx(None, nCode, wParam, lParam)

        self._c_hook_fn = HOOKPROC(low_level_proc)
        hook_id = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._c_hook_fn, None, 0)
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        if hook_id:
            user32.UnhookWindowsHookEx(hook_id)

    def _reset_empty_state(self) -> None:
        self._req_seq += 1  # Invalidate any in-flight HTTP request immediately
        if self._debounce_after_id:
            self.root.after_cancel(self._debounce_after_id)
            self._debounce_after_id = None
        self.shadow_buffer.clear()
        self._select_all_armed = False
        self.last_checked_text = ""
        if not self.paused:
            self._set_pill_status("idle", "ViTelex AI")
        self.hide_card()

    def _poll_events(self) -> None:
        had_typing = False
        while not self.event_q.empty():
            etype, val = self.event_q.get_nowait()
            if etype == "TOGGLE_PILL":
                self._toggle_pill_visibility()
            elif etype == "ALT_S":
                if self.card_visible and self.current_suggestion:
                    self.accept_suggestion()
                else:
                    self._trigger_check(force=True)
            elif etype == "TAB_ACCEPT":
                self.accept_suggestion()
            elif etype == "ESC_DISMISS":
                self._dismiss_current()
            elif etype == "SELECT_ALL":
                self._select_all_armed = True
            elif etype == "CLEAR_BUFFER":
                self._reset_empty_state()
            elif etype in ("BACKSPACE", "DELETE_KEY"):
                if self._select_all_armed:
                    # Ctrl+A followed by Delete or Backspace -> entire input cleared!
                    self._reset_empty_state()
                else:
                    if etype == "BACKSPACE" and self.shadow_buffer:
                        self.shadow_buffer.pop()
                    if not self.shadow_buffer:
                        self.hide_card()
                    had_typing = True
            elif etype == "TYPED_CHAR" and val:
                if self._select_all_armed:
                    self.shadow_buffer.clear()
                    self._select_all_armed = False
                self.shadow_buffer.append(val)
                had_typing = True
            elif etype == "TYPED_KEY":
                if self._select_all_armed:
                    self.shadow_buffer.clear()
                    self._select_all_armed = False
                if val == 32:
                    self.shadow_buffer.append(" ")
                elif 65 <= val <= 90:
                    self.shadow_buffer.append(chr(val).lower())
                had_typing = True

        if had_typing and not self.paused:
            if self._debounce_after_id:
                self.root.after_cancel(self._debounce_after_id)
            self._debounce_after_id = self.root.after(self.debounce_ms, lambda: self._trigger_check(force=False))

        self.root.after(45, self._poll_events)

    def _trigger_check(self, force: bool = False) -> None:
        if self.paused or self.edit_modal_open:
            return
        seq = self._req_seq = self._req_seq + 1
        threading.Thread(target=self._worker_check, args=(seq, force), daemon=True).start()

    def _worker_check(self, seq: int, force: bool) -> None:
        info = self.uia.read_focused()
        proc = str(info.get("process", "")).lower()
        if not force:
            if proc in IDE_AND_TERMINAL_PROCESSES:
                return
            if self.skip_browsers and proc in BROWSER_PROCESSES:
                return
        if info.get("is_password"):
            return

        has_pattern = bool(info.get("has_pattern"))
        uia_raw = str(info.get("text", ""))
        uia_text = uia_raw.strip()
        used_shadow = False

        if uia_text:
            if self.last_target_hwnd:
                self._uia_verified_hwnds.add(self.last_target_hwnd)
            raw_text = uia_raw
        elif has_pattern or (self.last_target_hwnd in self._uia_verified_hwnds):
            # UIA works on this control and reports EMPTY -> box was cleared (never resurrect stale shadow_buffer!)
            self.root.after(0, self._reset_empty_state)
            return
        else:
            raw_text = "".join(self.shadow_buffer)
            used_shadow = True

        trimmed = raw_text.strip()
        low_trim = trimmed.lower()
        # Ignore empty inputs & common chat box placeholders ('Aa', 'Nhập tin nhắn', 'Ask anything...')
        if (
            len(trimmed) < 2
            or len(trimmed) > 550
            or low_trim in ("aa", "nhập tin nhắn", "nhập tin nhắn...", "type a message")
            or low_trim.startswith("ask anything,")
        ):
            self.root.after(0, self._reset_empty_state)
            return
        if not force and (trimmed == self.last_checked_text or trimmed == self.dismissed_text):
            return

        self.last_checked_text = trimmed
        self.root.after(0, lambda: self._set_pill_status("loading", "Đang dò..."))

        resp = call_daemon(
            self.daemon_url,
            "/api/suggest",
            method="POST",
            payload={"text": raw_text, "contact_id": self.contact_id},
        )
        if seq != self._req_seq:
            return

        def _finish_ui() -> None:
            if not resp.get("ok"):
                self._set_pill_status("offline", "AI Offline")
                self.hide_card()
                return
            if resp.get("has_changes") and resp.get("suggestion"):
                cnt = resp.get("change_count", 1)
                self._set_pill_status("fix", f"{cnt} gợi ý")
                self.show_suggestion_card(resp, rect=info.get("rect", [0, 0, 0, 0]), used_shadow=used_shadow)
            else:
                self._set_pill_status("idle", "✓ Chuẩn")
                self.hide_card()

        self.root.after(0, _finish_ui)

    def show_suggestion_card(self, resp: Dict[str, Any], rect: List[int], used_shadow: bool) -> None:
        self.current_suggestion = {**resp, "used_shadow": used_shadow}
        self.card_contact_lbl.configure(text=resp.get("contact_id", self.contact_id))
        self.card_latency_lbl.configure(text=f"{resp.get('latency_ms', 0)} ms")

        self.diff_text.configure(state="normal")
        self.diff_text.delete("1.0", "end")
        diffs = resp.get("diffs") or []
        if not diffs:
            self.diff_text.insert("end", resp.get("suggestion", ""), "equal")
        else:
            for idx, seg in enumerate(diffs):
                if idx > 0:
                    self.diff_text.insert("end", " ", "equal")
                op = seg.get("op")
                if op == "equal":
                    self.diff_text.insert("end", seg.get("text", ""), "equal")
                elif op == "replace":
                    self.diff_text.insert("end", seg.get("old", ""), "del")
                    self.diff_text.insert("end", " " + seg.get("new", ""), "ins")
                elif op == "delete":
                    self.diff_text.insert("end", seg.get("old", ""), "del")
                elif op == "insert":
                    self.diff_text.insert("end", seg.get("new", ""), "ins")

        # Auto-compact height (1 line for short chat, up to 4 lines for long paragraphs)
        approx_chars = len(self.diff_text.get("1.0", "end-1c"))
        line_h = max(1, min(4, (approx_chars // 42) + 1))
        self.diff_text.configure(height=line_h, state="disabled")

        self.card_win.update_idletasks()
        cw = self.card_win.winfo_reqwidth()
        ch = self.card_win.winfo_reqheight()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()

        # Place card cleanly OUTSIDE & ABOVE the input bar (NEVER touch or move `pill_win` onto input!)
        if rect and len(rect) == 4 and (rect[2] - rect[0]) > 20:
            left, top, right, bottom = rect
            x = max(12, min(sw - cw - 12, right - cw))
            y = top - ch - 18 if top > ch + 24 else min(sh - ch - 14, bottom + 14)
        else:
            # Fallback: dock neatly at bottom-right above chat bar zone
            x = sw - cw - 24
            y = sh - ch - 115

        self.card_win.geometry(f"+{int(x)}+{int(y)}")
        self.card_win.deiconify()
        self.card_visible = True

    def hide_card(self) -> None:
        self.card_win.withdraw()
        self.card_visible = False

    def _dismiss_current(self) -> None:
        if self.current_suggestion:
            self.dismissed_text = str(self.current_suggestion.get("raw_text", "")).strip()
        self._set_pill_status("idle", "Đã bỏ qua")
        self.hide_card()

    def _replace_in_target_window(self, final_text: str) -> None:
        # Save existing clipboard text if any
        old_clip: Optional[str] = None
        try:
            old_clip = self.root.clipboard_get()
        except Exception:
            old_clip = None

        self.root.clipboard_clear()
        self.root.clipboard_append(final_text)
        self.root.update()

        if self.last_target_hwnd:
            user32.SetForegroundWindow(self.last_target_hwnd)
            time.sleep(0.04)

        send_ctrl_chord(VK_A)
        time.sleep(0.03)
        send_ctrl_chord(VK_V)

        def _restore_clip() -> None:
            if old_clip is not None:
                try:
                    self.root.clipboard_clear()
                    self.root.clipboard_append(old_clip)
                except Exception:
                    pass

        self.root.after(220, _restore_clip)

    def accept_suggestion(self, custom_final: Optional[str] = None) -> None:
        if not self.current_suggestion:
            return
        snap = self.current_suggestion
        final_text = custom_final if custom_final is not None else str(snap.get("suggestion", ""))
        if not final_text:
            return

        self.last_checked_text = final_text.strip()
        self.dismissed_text = ""
        self.shadow_buffer = list(final_text)
        self.hide_card()
        self._set_pill_status("idle", "✓ Đã sửa")
        self._replace_in_target_window(final_text)

        def _commit_bg() -> None:
            res = call_daemon(
                self.daemon_url,
                "/api/commit",
                method="POST",
                payload={
                    "raw_text": snap.get("raw_text", ""),
                    "ai_suggestion": snap.get("suggestion", ""),
                    "user_final": final_text,
                    "contact_id": snap.get("contact_id", self.contact_id),
                },
            )
            learned = res.get("learned") or []
            if learned:
                first = learned[0]
                self.root.after(
                    0,
                    lambda: self.show_toast(
                        f"✨ AI đã học [{self.contact_id}]: '{first['source']}' → '{first['target']}'"
                    ),
                )

        threading.Thread(target=_commit_bg, daemon=True).start()

    def open_post_edit_dialog(self) -> None:
        if not self.current_suggestion or self.edit_modal_open:
            return
        self.edit_modal_open = True
        suggested = str(self.current_suggestion.get("suggestion", ""))

        dlg = tk.Toplevel(self.root)
        dlg.title("ViTelex — Sửa lại & Dạy AI học ngay")
        dlg.attributes("-topmost", True)
        dlg.configure(bg="#ffffff", padx=14, pady=12)
        dlg.geometry(f"440x155+{self.card_win.winfo_x()}+{self.card_win.winfo_y()}")

        tk.Label(
            dlg,
            text="Chỉnh câu đúng ý bạn (Nhấn Enter để thay thế & dạy AI nhớ văn phong):",
            fg="#0f766e",
            bg="#ffffff",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        txt = tk.Text(dlg, height=3, font=("Segoe UI", 10), wrap="word", padx=8, pady=6, highlightthickness=1, highlightbackground="#14b8a6")
        txt.insert("1.0", suggested)
        txt.pack(fill="x", pady=(0, 8))
        txt.focus_set()

        def _save(_e: Any = None) -> str:
            edited = txt.get("1.0", "end-1c").strip()
            self.edit_modal_open = False
            dlg.destroy()
            if edited:
                self.accept_suggestion(custom_final=edited)
            return "break"

        def _cancel() -> None:
            self.edit_modal_open = False
            dlg.destroy()

        txt.bind("<Return>", _save)
        dlg.protocol("WM_DELETE_WINDOW", _cancel)

        row = tk.Frame(dlg, bg="#ffffff")
        row.pack(fill="x")
        tk.Button(row, text="💾 Lưu & Dạy AI (Enter)", bg="#11a683", fg="#ffffff", relief="flat", font=("Segoe UI", 9, "bold"), padx=10, command=_save).pack(side="left")
        tk.Button(row, text="Hủy", bg="#f1f5f9", fg="#334155", relief="flat", font=("Segoe UI", 9), padx=10, command=_cancel).pack(side="left", padx=6)

    def quit(self) -> None:
        self.uia.close()
        self.root.quit()

    def run(self) -> None:
        print("[Widget] ViTelex Grammarly Floating Widget đang chạy! (Chuột phải vào nút nổi để tùy chỉnh)")
        try:
            self.root.mainloop()
        finally:
            self.uia.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="ViTelex Grammarly Floating Widget for Windows")
    parser.add_argument("--daemon", type=str, default="http://127.0.0.1:8765")
    parser.add_argument("--debounce-ms", type=int, default=650)
    parser.add_argument("--skip-browsers", action="store_true", help="Skip browser windows when Chrome/Edge Extension is active")
    parser.add_argument("--no-pill", action="store_true", help="Hide the small status pill; only pop up the suggestion card when needed")
    args = parser.parse_args()

    app = WindowsGrammarlyOverlay(
        daemon_url=args.daemon,
        debounce_ms=args.debounce_ms,
        skip_browsers=args.skip_browsers,
        show_pill=not args.no_pill,
    )
    app.run()


if __name__ == "__main__":
    main()

"""Zero-Dependency Local Web UI for ViTelex-SLM v2 (Chat + Post-Edit + Live Style Memory).

Uses Python's built-in `http.server` — requires ZERO extra pip packages!
Provides a clean Messenger-like multi-contact interface where you:
1. Switch between contacts ('ban_than', 'giang_vien', or create your own).
2. Add incoming partner messages to test 3-5 turn Dialogue Context grounding.
3. Type noisy Vietnamese -> click 'AI Sửa Nhanh' -> freely edit AI's suggestion -> click
   'Gửi & Dạy AI Học Luôn' and watch the Live Style Memory sidebar update immediately!

Usage:
    py -3.11 scripts/web_demo_v2.py --gguf checkpoints/sailor2_1b_preserve_q4_k_m.gguf
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.personalized_normalizer import PersonalizedDialogueSLM
from src.user_style_memory import UserStyleMemory

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>ViTelex-SLM v2 — Personalized & Continual Learning Studio</title>
<style>
  :root { --bg:#0f172a; --panel:#1e293b; --card:#334155; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --txt:#f8fafc; --muted:#94a3b8; }
  * { box-sizing:border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { margin:0; background:var(--bg); color:var(--txt); display:grid; grid-template-columns: 280px 1fr 340px; height:100vh; }
  .col { padding:16px; display:flex; flex-direction:column; gap:12px; border-right:1px solid #334155; overflow-y:auto; }
  h2, h3 { margin:0; font-size:15px; color:var(--accent); }
  .contact-btn { padding:10px 12px; border-radius:8px; border:1px solid #475569; background:var(--panel); color:var(--txt); cursor:pointer; text-align:left; }
  .contact-btn.active { border-color:var(--accent); background:#0c4a6e; font-weight:600; }
  .chat-box { flex:1; background:var(--panel); border-radius:10px; padding:14px; overflow-y:auto; display:flex; flex-direction:column; gap:8px; }
  .msg { max-width:78%; padding:9px 13px; border-radius:12px; font-size:14px; line-height:1.4; }
  .msg.partner { align-self:flex-start; background:var(--card); }
  .msg.me { align-self:flex-end; background:#0284c7; }
  .controls { background:var(--panel); padding:14px; border-radius:10px; display:flex; flex-direction:column; gap:10px; }
  input, textarea { width:100%; padding:9px 11px; border-radius:8px; border:1px solid #475569; background:#0f172a; color:var(--txt); font-size:14px; }
  .row { display:flex; gap:8px; }
  button { padding:9px 14px; border-radius:8px; border:none; cursor:pointer; font-weight:600; font-size:13px; }
  .btn-primary { background:var(--accent); color:#0f172a; }
  .btn-success { background:var(--ok); color:#052e16; }
  .btn-sub { background:var(--card); color:var(--txt); }
  .badge { font-size:12px; padding:5px 8px; border-radius:6px; background:#064e3b; color:#6ee7b7; margin-top:4px; }
  pre { margin:0; font-size:12px; white-space:pre-wrap; color:#cbd5e1; background:var(--panel); padding:10px; border-radius:8px; }
  .muted { color:var(--muted); font-size:12px; }
</style>
</head>
<body>
  <!-- Left: Contacts -->
  <div class="col">
    <h2>1. Người đang chat (Style)</h2>
    <div id="contactList" style="display:flex;flex-direction:column;gap:6px;"></div>
    <div class="row">
      <input id="newContact" placeholder="Thêm người nhận (vd: sep_nam)"/>
      <button class="btn-sub" onclick="addContact()">+</button>
    </div>
    <hr style="border-color:#334155;width:100%"/>
    <h3>Giả lập tin nhắn đối phương</h3>
    <div class="muted">Thêm câu đối phương vừa nhắn để kiểm tra khả năng nhớ ngữ cảnh 3–5 lượt (VD: "Thằng Tú nay nghỉ học hả?"):</div>
    <input id="partnerInput" placeholder="Nhập lời đối phương..."/>
    <button class="btn-sub" onclick="sendPartner()">+ Đưa vào hội thoại</button>
  </div>

  <!-- Center: Chat & Post-Edit Loop -->
  <div class="col">
    <h2 id="chatHeader">Khung hội thoại: ban_than</h2>
    <div class="chat-box" id="chatBox"></div>

    <div class="controls">
      <div class="muted">Bước 1: Gõ tin nhắn nháp (không dấu / lỗi Telex / viết tắt):</div>
      <div class="row">
        <input id="rawInput" placeholder="VD: mai di da banh ko m / hoi tu xem sao / em nop bao cao ko kip thay oi" onkeydown="if(event.key==='Enter')suggestAI()"/>
        <button class="btn-primary" onclick="suggestAI()">AI Sửa Nhanh</button>
      </div>

      <div id="editPanel" style="display:none;flex-direction:column;gap:6px;border-top:1px solid #334155;padding-top:10px;">
        <div class="muted" id="aiMeta"></div>
        <label style="font-size:13px;color:#fbbf24;font-weight:600;">Bước 2: Chỉnh sửa lại câu của AI nếu chưa đúng ý bạn (AI sẽ học ngay lập tức!):</label>
        <div class="row">
          <input id="editedInput" onkeydown="if(event.key==='Enter')commitTurn()"/>
          <button class="btn-success" onclick="commitTurn()">Gửi & Dạy AI Học Luôn</button>
        </div>
      </div>
      <div id="learnedToast"></div>
    </div>
  </div>

  <!-- Right: Live Style Memory Inspector -->
  <div class="col" style="border-right:none;">
    <h2>3. Bộ Nhớ Văn Phong (Live)</h2>
    <div class="muted">Cập nhật tức thì (&lt;1 ms) sau mỗi lần bạn sửa câu gợi ý của AI &amp; tự lưu vào Replay Buffer cho LoRA:</div>
    <pre id="memoryView">Đang tải...</pre>
  </div>

<script>
let currentContact = "ban_than";
let contacts = ["ban_than", "giang_vien", "nhom_do_an"];
let lastRaw = "", lastAISuggestion = "";

function renderContacts() {
  const box = document.getElementById("contactList");
  box.innerHTML = "";
  contacts.forEach(c => {
    const b = document.createElement("button");
    b.className = "contact-btn" + (c === currentContact ? " active" : "");
    b.textContent = c;
    b.onclick = () => { currentContact = c; document.getElementById("chatHeader").textContent = "Khung hội thoại: " + c; renderContacts(); refreshState(); };
    box.appendChild(b);
  });
}
function addContact() {
  const v = document.getElementById("newContact").value.trim();
  if (v && !contacts.includes(v)) { contacts.push(v); currentContact = v; document.getElementById("newContact").value = ""; renderContacts(); refreshState(); }
}
async function api(path, body) {
  const r = await fetch(path, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body) });
  return await r.json();
}
async function refreshState() {
  const data = await api("/api/state", { contact_id: currentContact });
  const box = document.getElementById("chatBox");
  box.innerHTML = "";
  (data.turns || []).forEach(t => {
    const d = document.createElement("div");
    const isMe = t.startsWith("Tôi:");
    d.className = "msg " + (isMe ? "me" : "partner");
    d.textContent = t;
    box.appendChild(d);
  });
  box.scrollTop = box.scrollHeight;
  document.getElementById("memoryView").textContent = JSON.stringify(data.memory, null, 2);
}
async function sendPartner() {
  const inp = document.getElementById("partnerInput");
  if (!inp.value.trim()) return;
  await api("/api/partner", { contact_id: currentContact, message: inp.value.trim() });
  inp.value = "";
  refreshState();
}
async function suggestAI() {
  const raw = document.getElementById("rawInput").value.trim();
  if (!raw) return;
  lastRaw = raw;
  const res = await api("/api/suggest", { contact_id: currentContact, raw_text: raw });
  lastAISuggestion = res.final_output;
  document.getElementById("editPanel").style.display = "flex";
  document.getElementById("editedInput").value = res.final_output;
  const notes = (res.applied_notes && res.applied_notes.length) ? " | Áp dụng: " + res.applied_notes.join("; ") : "";
  document.getElementById("aiMeta").textContent = `Gợi ý của AI (${res.latency_ms} ms): "${res.final_output}"${notes}`;
  document.getElementById("editedInput").focus();
}
async function commitTurn() {
  const finalTxt = document.getElementById("editedInput").value.trim();
  if (!finalTxt) return;
  const res = await api("/api/commit", {
    contact_id: currentContact,
    raw_input: lastRaw,
    ai_suggestion: lastAISuggestion,
    user_final: finalTxt
  });
  document.getElementById("rawInput").value = "";
  document.getElementById("editPanel").style.display = "none";
  const toast = document.getElementById("learnedToast");
  if (res.updates && res.updates.length) {
    toast.innerHTML = res.updates.map(u => `<div class="badge">+ ${u}</div>`).join("");
  } else {
    toast.innerHTML = `<div class="muted">Đã duyệt gợi ý (không cần chỉnh sửa thêm).</div>`;
  }
  refreshState();
}
renderContacts();
refreshState();
</script>
</body>
</html>
"""


def run_server(engine: PersonalizedDialogueSLM, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return  # Keep console clean

        def _send_json(self, obj: object) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            cid = payload.get("contact_id", "ban_than")

            if self.path == "/api/state":
                engine.style_memory.ensure_contact(cid)
                self._send_json(
                    {
                        "turns": engine.get_recent_turns(cid),
                        "memory": engine.style_memory.summary_dict(cid),
                    }
                )
            elif self.path == "/api/partner":
                engine.add_partner_turn(cid, payload.get("message", ""))
                self._send_json({"ok": True})
            elif self.path == "/api/suggest":
                res = engine.suggest(payload.get("raw_text", ""), contact_id=cid)
                self._send_json(
                    {
                        "base_slm_output": res.base_slm_output,
                        "final_output": res.final_output,
                        "applied_notes": res.applied_notes,
                        "latency_ms": res.latency_ms,
                    }
                )
            elif self.path == "/api/commit":
                updates = engine.commit_user_turn(
                    raw_input=payload.get("raw_input", ""),
                    ai_suggestion=payload.get("ai_suggestion", ""),
                    user_final_text=payload.get("user_final", ""),
                    contact_id=cid,
                )
                self._send_json({"updates": [u.description for u in updates]})
            else:
                self._send_json({"error": "unknown endpoint"})

    server = HTTPServer((host, port), Handler)
    print(f"\n=== ViTelex-SLM v2 Web Studio đang chạy tại: http://{host}:{port} ===")
    print("Mở đường dẫn trên bằng Chrome/Edge để chat, chỉnh sửa câu của AI và xem AI học trực tiếp!")
    print("Nhấn Ctrl+C để dừng server.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng server.")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Local Web Demo for ViTelex-SLM v2")
    parser.add_argument("--gguf", type=Path, default=Path("checkpoints/sailor2_1b_preserve_q4_k_m.gguf"))
    parser.add_argument("--stat", action="store_true")
    parser.add_argument("--memory-file", type=Path, default=Path("data/user_memory/user_style_memory.json"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    memory = UserStyleMemory(storage_path=args.memory_file)
    if not args.stat and args.gguf.exists():
        print(f"[Init] Đang nạp mô hình GGUF: {args.gguf} ...")
        engine = PersonalizedDialogueSLM.from_gguf(args.gguf, style_memory=memory)
    else:
        engine = PersonalizedDialogueSLM(style_memory=memory)

    run_server(engine, args.host, args.port)


if __name__ == "__main__":
    main()

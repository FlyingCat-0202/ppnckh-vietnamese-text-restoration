/**
 * ViTelex Grammarly — Content Script (Shadow DOM + Top-Layer Popover)
 *
 * Provides Grammarly-style floating status pill, word-level red/emerald diff card,
 * Tab/Alt+S one-keystroke accept, inline Post-Edit ("Sửa lại & Dạy AI"), and
 * automatic chat-context extraction for Messenger, Zalo Web, Telegram Web, Gmail, etc.
 */

(() => {
  if (window.__VITELEX_GRAMMARLY_INSTALLED__) return;
  window.__VITELEX_GRAMMARLY_INSTALLED__ = true;

  const EDITABLE_SELECTOR = [
    'textarea:not([readonly]):not([disabled])',
    'input[type="text"]:not([readonly]):not([disabled])',
    'input[type="search"]:not([readonly]):not([disabled])',
    'input:not([type]):not([readonly]):not([disabled])',
    '[contenteditable="true"]',
    '[contenteditable="plaintext-only"]',
    '[role="textbox"]'
  ].join(',');

  // Skip web code editors automatically (Monaco, CodeMirror, Ace)
  const CODE_EDITOR_CONTAINERS = '.monaco-editor, .cm-editor, .cm-content, .ace_editor, .CodeMirror';

  let activeEl = null;
  let debounceTimer = null;
  let debounceMs = 600;
  let isPaused = false;
  let requestSeq = 0;
  let lastCheckedText = '';
  let dismissedText = '';
  let currentSuggestion = null; // { rawText, suggestion, diffs, notes, latencyMs, contactId, context }
  let isEditingCard = false;
  let rafPending = false;

  // Create Shadow DOM host promoted to Top Layer via `popover="manual"`
  const host = document.createElement('div');
  host.id = 'vitelex-grammarly-root';
  const supportsPopover = Object.hasOwn(HTMLElement.prototype, 'popover');
  if (supportsPopover) {
    host.setAttribute('popover', 'manual');
  }
  const shadow = host.attachShadow({ mode: 'open' });

  const styleEl = document.createElement('style');
  styleEl.textContent = `
    :host {
      all: initial;
      position: fixed;
      inset: 0;
      width: 0;
      height: 0;
      overflow: visible;
      border: 0;
      padding: 0;
      margin: 0;
      background: transparent;
      pointer-events: none;
      z-index: 2147483646;
      font-family: 'Segoe UI', Inter, system-ui, -apple-system, sans-serif;
    }
    .vt-sr-only {
      position: absolute;
      width: 1px;
      height: 1px;
      overflow: hidden;
      clip: rect(0 0 0 0);
      white-space: nowrap;
    }
    .vt-pill {
      position: fixed;
      display: none;
      align-items: center;
      gap: 5px;
      height: 26px;
      padding: 0 9px;
      border-radius: 999px;
      border: 1px solid rgba(15, 23, 42, 0.12);
      background: #ffffff;
      color: #0f172a;
      box-shadow: 0 3px 12px rgba(15, 23, 42, 0.16);
      cursor: pointer;
      pointer-events: auto;
      user-select: none;
      font-size: 12px;
      font-weight: 600;
      transition: transform 0.14s ease, box-shadow 0.14s ease, opacity 0.14s ease;
      transition-behavior: allow-discrete;
    }
    .vt-pill:hover {
      transform: translateY(-1px);
      box-shadow: 0 6px 16px rgba(15, 23, 42, 0.22);
    }
    .vt-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: #15c39a;
      flex-shrink: 0;
    }
    .vt-pill[data-state="loading"] .vt-dot {
      background: transparent;
      border: 2px solid #15c39a;
      border-top-color: transparent;
      animation: vt-spin 0.7s linear infinite;
    }
    .vt-pill[data-state="has-fix"] {
      background: #fff1f2;
      border-color: #fda4af;
      color: #be123c;
    }
    .vt-pill[data-state="has-fix"] .vt-dot {
      background: #e11d48;
    }
    .vt-pill[data-state="paused"] {
      background: #f1f5f9;
      color: #64748b;
    }
    .vt-pill[data-state="paused"] .vt-dot {
      background: #94a3b8;
    }
    .vt-pill[data-state="offline"] .vt-dot {
      background: #f59e0b;
    }
    @keyframes vt-spin {
      to { transform: rotate(360deg); }
    }

    .vt-card {
      position: fixed;
      display: none;
      flex-direction: column;
      gap: 10px;
      width: min(410px, calc(100vw - 24px));
      padding: 13px 15px;
      border-radius: 14px;
      background: #ffffff;
      color: #0f172a;
      border: 1px solid #e2e8f0;
      box-shadow: 0 14px 36px rgba(15, 23, 42, 0.20), 0 2px 8px rgba(15, 23, 42, 0.08);
      pointer-events: auto;
      font-size: 13.5px;
      line-height: 1.45;
      transition: opacity 0.15s ease, transform 0.15s ease;
      transition-behavior: allow-discrete;
    }
    .vt-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .vt-brand {
      display: flex;
      align-items: center;
      gap: 7px;
      font-weight: 700;
      font-size: 12.5px;
      color: #0f766e;
    }
    .vt-logo {
      width: 20px;
      height: 20px;
      border-radius: 50%;
      background: linear-gradient(135deg, #15c39a, #0d9488);
      color: #fff;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 11px;
      font-weight: 800;
    }
    .vt-meta {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .vt-chip {
      font-size: 11px;
      padding: 2px 7px;
      border-radius: 999px;
      background: #f0fdfa;
      color: #0f766e;
      border: 1px solid #99f6e4;
      font-weight: 600;
    }
    .vt-latency {
      font-size: 11px;
      color: #64748b;
    }
    .vt-close {
      border: none;
      background: transparent;
      color: #64748b;
      font-size: 17px;
      line-height: 1;
      padding: 2px 5px;
      border-radius: 6px;
      cursor: pointer;
    }
    .vt-close:hover, .vt-close:focus-visible {
      background: #f1f5f9;
      color: #0f172a;
      outline: 2px solid #15c39a;
    }
    .vt-diff-box {
      padding: 10px 12px;
      border-radius: 10px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      word-break: break-word;
      max-height: 150px;
      overflow-y: auto;
    }
    .vt-del {
      background: #ffe4e6;
      color: #be123c;
      text-decoration: line-through;
      padding: 1px 4px;
      border-radius: 4px;
      margin-right: 3px;
    }
    .vt-ins {
      background: #d1fae5;
      color: #065f46;
      font-weight: 700;
      padding: 1px 5px;
      border-radius: 4px;
      border-bottom: 2px solid #10b981;
    }
    .vt-edit-wrap {
      display: none;
      flex-direction: column;
      gap: 6px;
    }
    .vt-edit-label {
      font-size: 11.5px;
      color: #0f766e;
      font-weight: 600;
    }
    .vt-edit-input {
      width: 100%;
      box-sizing: border-box;
      padding: 8px 10px;
      border-radius: 8px;
      border: 1.5px solid #14b8a6;
      font-size: 13.5px;
      font-family: inherit;
      color: #0f172a;
      background: #ffffff;
      resize: vertical;
      min-height: 40px;
    }
    .vt-edit-input:focus {
      outline: none;
      box-shadow: 0 0 0 3px rgba(20, 184, 166, 0.2);
    }
    .vt-actions {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      flex-wrap: wrap;
    }
    .vt-btn-group {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .vt-btn {
      border: none;
      border-radius: 8px;
      padding: 6px 11px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      font-family: inherit;
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }
    .vt-btn:focus-visible {
      outline: 2px solid #0d9488;
      outline-offset: 1px;
    }
    .vt-btn-accept {
      background: #11a683;
      color: #ffffff;
    }
    .vt-btn-accept:hover {
      background: #0d9488;
    }
    .vt-kbd {
      font-size: 10.5px;
      padding: 1px 5px;
      border-radius: 4px;
      background: rgba(255, 255, 255, 0.24);
      font-weight: 700;
    }
    .vt-btn-edit {
      background: #f0fdfa;
      color: #0f766e;
      border: 1px solid #99f6e4;
    }
    .vt-btn-edit:hover {
      background: #ccfbf1;
    }
    .vt-btn-ghost {
      background: transparent;
      color: #64748b;
      padding: 6px 8px;
    }
    .vt-btn-ghost:hover {
      background: #f1f5f9;
      color: #0f172a;
    }
    .vt-toast {
      position: fixed;
      bottom: 20px;
      right: 20px;
      display: none;
      padding: 8px 13px;
      border-radius: 10px;
      background: #065f46;
      color: #ecfdf5;
      font-size: 12.5px;
      font-weight: 600;
      box-shadow: 0 8px 24px rgba(15, 23, 42, 0.22);
      pointer-events: auto;
    }
    @media (prefers-reduced-motion: reduce) {
      .vt-pill, .vt-card {
        transition: none;
      }
      .vt-pill[data-state="loading"] .vt-dot {
        animation: none;
        background: #15c39a;
      }
    }
  `;

  const liveRegion = document.createElement('div');
  liveRegion.className = 'vt-sr-only';
  liveRegion.setAttribute('aria-live', 'polite');

  const pill = document.createElement('button');
  pill.type = 'button';
  pill.className = 'vt-pill';
  pill.dataset.state = 'idle';
  pill.title = 'ViTelex Grammarly AI — Bấm để kiểm tra ngay (Alt+S chấp nhận)';
  pill.innerHTML = `<span class="vt-dot"></span><span class="vt-pill-text">ViTelex</span>`;

  const card = document.createElement('div');
  card.className = 'vt-card';
  card.setAttribute('role', 'region');
  card.setAttribute('aria-label', 'Đề xuất sửa văn bản tiếng Việt ViTelex');
  card.innerHTML = `
    <div class="vt-header">
      <div class="vt-brand">
        <span class="vt-logo">V</span>
        <span>Gợi ý chuẩn hóa</span>
        <span class="vt-chip" id="vtContactChip">ban_than</span>
      </div>
      <div class="vt-meta">
        <span class="vt-latency" id="vtLatency"></span>
        <button type="button" class="vt-close" id="vtCloseBtn" title="Đóng (Esc)" aria-label="Đóng thẻ gợi ý">×</button>
      </div>
    </div>
    <div class="vt-diff-box" id="vtDiffBox"></div>
    <div class="vt-edit-wrap" id="vtEditWrap">
      <label class="vt-edit-label" for="vtEditInput">Chỉnh lại đúng ý bạn (AI sẽ học ngay lập tức):</label>
      <textarea class="vt-edit-input" id="vtEditInput" rows="2"></textarea>
    </div>
    <div class="vt-actions">
      <div class="vt-btn-group">
        <button type="button" class="vt-btn vt-btn-accept" id="vtAcceptBtn">
          <span>Chấp nhận</span><span class="vt-kbd">Tab</span>
        </button>
        <button type="button" class="vt-btn vt-btn-edit" id="vtEditBtn">✏️ Sửa &amp; Dạy AI</button>
        <button type="button" class="vt-btn vt-btn-ghost" id="vtDismissBtn">Bỏ qua</button>
      </div>
      <button type="button" class="vt-btn vt-btn-ghost" id="vtPauseBtn" title="Tạm tắt khi gõ code">⏸ Tạm tắt</button>
    </div>
  `;

  const toast = document.createElement('div');
  toast.className = 'vt-toast';

  shadow.append(styleEl, liveRegion, pill, card, toast);

  function ensureMounted() {
    if (!document.body) return;
    if (!host.isConnected) {
      document.body.appendChild(host);
    }
    if (supportsPopover) {
      try {
        if (!host.matches(':popover-open')) {
          host.showPopover();
        }
      } catch (_e) {
        // Fallback already styled with fixed top-level z-index
      }
    }
  }

  function announcePolite(msg) {
    if (typeof host.ariaNotify === 'function') {
      try {
        host.ariaNotify(msg);
        return;
      } catch (_e) {}
    }
    liveRegion.textContent = msg;
  }

  function showToast(msg, ms = 2400) {
    ensureMounted();
    toast.textContent = msg;
    toast.style.display = 'block';
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => {
      toast.style.display = 'none';
    }, ms);
  }

  function isSupportedEditable(el) {
    if (!el || !(el instanceof HTMLElement)) return false;
    if (!el.matches(EDITABLE_SELECTOR)) return false;
    if (el.closest(CODE_EDITOR_CONTAINERS)) return false;
    if (el instanceof HTMLInputElement && el.type === 'password') return false;
    const rect = el.getBoundingClientRect();
    return rect.width >= 80 && rect.height >= 20;
  }

  function readElementText(el) {
    if (!el) return '';
    if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) {
      return el.value || '';
    }
    return (el.innerText || el.textContent || '').replace(/\u00a0/g, ' ');
  }

  function replaceElementText(el, newText) {
    if (!el) return;
    el.focus();

    if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) {
      const proto = el instanceof HTMLTextAreaElement
        ? window.HTMLTextAreaElement.prototype
        : window.HTMLInputElement.prototype;
      const nativeSetter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
      if (nativeSetter) {
        nativeSetter.call(el, newText);
      } else {
        el.value = newText;
      }
      el.dispatchEvent(new InputEvent('input', {
        bubbles: true,
        data: newText,
        inputType: 'insertReplacementText'
      }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
      el.setSelectionRange(newText.length, newText.length);
      return;
    }

    // Contenteditable (Messenger Lexical, Zalo Web, Telegram Web, Gmail, etc.)
    const sel = window.getSelection();
    if (sel) {
      const range = document.createRange();
      range.selectNodeContents(el);
      sel.removeAllRanges();
      sel.addRange(range);
    }
    const ok = document.execCommand('insertText', false, newText);
    if (!ok || readElementText(el).trim() !== newText.trim()) {
      el.textContent = newText;
      el.dispatchEvent(new InputEvent('input', {
        bubbles: true,
        cancelable: true,
        data: newText,
        inputType: 'insertReplacementText'
      }));
    }
  }

  function slugifyContact(rawTitle) {
    if (!rawTitle) return 'ban_than';
    const clean = rawTitle
      .toLowerCase()
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .replace(/đ/g, 'd')
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .slice(0, 28);
    if (!clean) return 'ban_than';
    if (/(thay|co|ts|pgs|gv|giang_vien|prof)/.test(clean)) return 'giang_vien';
    return clean;
  }

  function extractPageChatContext() {
    const hostName = location.hostname;
    const turns = [];
    let detectedContact = 'ban_than';

    try {
      if (hostName.includes('messenger.com') || hostName.includes('facebook.com')) {
        const headerEl = document.querySelector('h1, [role="main"] h2 span, [role="banner"] h2');
        if (headerEl && headerEl.textContent) {
          detectedContact = slugifyContact(headerEl.textContent.trim());
        }
        const bubbles = document.querySelectorAll('[role="main"] [dir="auto"]');
        for (let i = Math.max(0, bubbles.length - 8); i < bubbles.length; i++) {
          const t = (bubbles[i].textContent || '').trim();
          if (t.length >= 3 && t.length <= 220 && (!activeEl || !activeEl.contains(bubbles[i]))) {
            turns.push(t);
          }
        }
      } else if (hostName.includes('zalo.me')) {
        const headerEl = document.querySelector('.header-title, #header .thread-chat-title');
        if (headerEl && headerEl.textContent) {
          detectedContact = slugifyContact(headerEl.textContent.trim());
        }
        const bubbles = document.querySelectorAll('.card--text, .text-message__container');
        for (let i = Math.max(0, bubbles.length - 6); i < bubbles.length; i++) {
          const t = (bubbles[i].textContent || '').trim();
          if (t.length >= 3 && t.length <= 220) turns.push(t);
        }
      } else if (hostName.includes('telegram.org')) {
        const headerEl = document.querySelector('.chat-info .peer-title, .top .user-title');
        if (headerEl && headerEl.textContent) {
          detectedContact = slugifyContact(headerEl.textContent.trim());
        }
        const bubbles = document.querySelectorAll('.message, .text-content');
        for (let i = Math.max(0, bubbles.length - 6); i < bubbles.length; i++) {
          const t = (bubbles[i].textContent || '').trim();
          if (t.length >= 3 && t.length <= 220) turns.push(t);
        }
      } else if (hostName.includes('mail.google.com')) {
        detectedContact = 'cong_viec';
      }
    } catch (_e) {}

    return {
      detectedContact,
      externalContext: turns.slice(-5)
    };
  }

  function schedulePositionUpdate() {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => {
      rafPending = false;
      updateOverlayPositions();
    });
  }

  function updateOverlayPositions() {
    if (!activeEl || !activeEl.isConnected) {
      pill.style.display = 'none';
      card.style.display = 'none';
      return;
    }
    const rect = activeEl.getBoundingClientRect();
    if (rect.width < 40 || rect.height < 16 || rect.bottom < 0 || rect.top > window.innerHeight) {
      pill.style.display = 'none';
      card.style.display = 'none';
      return;
    }

    ensureMounted();
    const hasText = readElementText(activeEl).trim().length >= 2;
    const cardOpen = card.style.display === 'flex';

    // Never cover the typing box! Hide the small pill when input is empty or when the suggestion card is already open.
    if (!hasText || cardOpen) {
      pill.style.display = 'none';
    } else {
      pill.style.display = 'inline-flex';
      const pillW = pill.offsetWidth || 68;
      const pillH = 24;
      const pillLeft = Math.min(window.innerWidth - pillW - 8, Math.max(8, rect.right - pillW));
      // Place OUTSIDE above the input bar so single-line chat boxes (Messenger 'Aa', Zalo) are 100% unobstructed
      const pillTop = rect.top >= pillH + 10
        ? rect.top - pillH - 6
        : Math.min(window.innerHeight - pillH - 6, rect.bottom + 6);
      pill.style.left = `${Math.round(pillLeft)}px`;
      pill.style.top = `${Math.round(pillTop)}px`;
    }

    if (cardOpen) {
      const cardRect = card.getBoundingClientRect();
      const cardW = cardRect.width || 390;
      const cardH = cardRect.height || 145;
      const left = Math.min(window.innerWidth - cardW - 12, Math.max(12, rect.right - cardW));
      // Viewport-aware flip with 16px clearance so chat input & toolbar stay completely visible
      const spaceAbove = rect.top;
      const top = spaceAbove >= cardH + 18
        ? Math.max(10, rect.top - cardH - 16)
        : Math.min(window.innerHeight - cardH - 10, rect.bottom + 12);
      card.style.left = `${Math.round(left)}px`;
      card.style.top = `${Math.round(top)}px`;
    }
  }

  function renderDiffHtml(diffs, fallbackSuggestion) {
    const box = shadow.getElementById('vtDiffBox');
    box.textContent = '';
    if (!Array.isArray(diffs) || diffs.length === 0) {
      box.textContent = fallbackSuggestion;
      return;
    }
    diffs.forEach((seg, idx) => {
      if (idx > 0) box.appendChild(document.createTextNode(' '));
      if (seg.op === 'equal') {
        box.appendChild(document.createTextNode(seg.text));
      } else if (seg.op === 'replace') {
        const del = document.createElement('span');
        del.className = 'vt-del';
        del.textContent = seg.old;
        const ins = document.createElement('span');
        ins.className = 'vt-ins';
        ins.textContent = seg.new;
        box.append(del, ins);
      } else if (seg.op === 'delete') {
        const del = document.createElement('span');
        del.className = 'vt-del';
        del.textContent = seg.old;
        box.appendChild(del);
      } else if (seg.op === 'insert') {
        const ins = document.createElement('span');
        ins.className = 'vt-ins';
        ins.textContent = seg.new;
        box.appendChild(ins);
      }
    });
  }

  function openSuggestionCard(payload) {
    currentSuggestion = payload;
    isEditingCard = false;
    shadow.getElementById('vtEditWrap').style.display = 'none';
    shadow.getElementById('vtDiffBox').style.display = 'block';
    shadow.getElementById('vtEditBtn').textContent = '✏️ Sửa & Dạy AI';
    shadow.getElementById('vtAcceptBtn').innerHTML = '<span>Chấp nhận</span><span class="vt-kbd">Tab</span>';
    shadow.getElementById('vtContactChip').textContent = payload.contactId || 'ban_than';
    shadow.getElementById('vtLatency').textContent = `${payload.latencyMs || 0} ms`;

    renderDiffHtml(payload.diffs, payload.suggestion);
    card.style.display = 'flex';
    schedulePositionUpdate();
    announcePolite('Có gợi ý chuẩn hóa tiếng Việt mới. Bấm Tab hoặc Alt+S để chấp nhận. Actions available');
  }

  function closeCard(returnFocus = false) {
    const hadFocusInside = shadow.activeElement !== null;
    card.style.display = 'none';
    currentSuggestion = null;
    isEditingCard = false;
    if ((returnFocus || hadFocusInside) && activeEl) {
      activeEl.focus();
    }
  }

  async function requestSuggestion(force = false) {
    if (!activeEl || isPaused) return;
    const rawText = readElementText(activeEl);
    const trimmed = rawText.trim();
    if (trimmed.length < 2) {
      pill.dataset.state = 'idle';
      pill.querySelector('.vt-pill-text').textContent = 'ViTelex';
      closeCard(false);
      return;
    }
    if (!force && (trimmed === lastCheckedText || trimmed === dismissedText)) {
      return;
    }
    lastCheckedText = trimmed;

    const mySeq = ++requestSeq;
    pill.dataset.state = 'loading';
    pill.querySelector('.vt-pill-text').textContent = 'Đang dò...';

    const { detectedContact, externalContext } = extractPageChatContext();
    let resp;
    try {
      resp = await chrome.runtime.sendMessage({
        type: 'SUGGEST_TEXT',
        text: rawText,
        hostname: location.hostname,
        detectedContact,
        externalContext
      });
    } catch (_err) {
      return;
    }

    if (mySeq !== requestSeq) return;
    // Ignore stale response if user kept typing while AI was inferring
    if (activeEl && readElementText(activeEl).trim() !== trimmed) {
      return;
    }

    if (!resp || resp.offline) {
      pill.dataset.state = 'offline';
      pill.querySelector('.vt-pill-text').textContent = 'AI Offline';
      closeCard(false);
      return;
    }
    if (resp.paused) {
      pill.dataset.state = 'paused';
      pill.querySelector('.vt-pill-text').textContent = 'Tạm tắt';
      closeCard(false);
      return;
    }

    if (resp.has_changes && resp.suggestion) {
      const count = resp.change_count || 1;
      pill.dataset.state = 'has-fix';
      pill.querySelector('.vt-pill-text').textContent = `${count} gợi ý`;
      openSuggestionCard({
        rawText,
        suggestion: resp.suggestion,
        diffs: resp.diffs || [],
        latencyMs: resp.latency_ms,
        contactId: resp.contact_id,
        externalContext
      });
    } else {
      pill.dataset.state = 'idle';
      pill.querySelector('.vt-pill-text').textContent = '✓ Chuẩn';
      closeCard(false);
    }
  }

  async function applyAndCommit(finalText) {
    if (!activeEl || !currentSuggestion) return;
    const snap = currentSuggestion;
    lastCheckedText = finalText.trim();
    dismissedText = '';
    replaceElementText(activeEl, finalText);
    pill.dataset.state = 'idle';
    pill.querySelector('.vt-pill-text').textContent = '✓ Đã sửa';
    closeCard(true);

    try {
      const commitResp = await chrome.runtime.sendMessage({
        type: 'COMMIT_FEEDBACK',
        rawText: snap.rawText,
        aiSuggestion: snap.suggestion,
        userFinal: finalText,
        contactId: snap.contactId,
        externalContext: snap.externalContext
      });
      if (commitResp && Array.isArray(commitResp.learned) && commitResp.learned.length > 0) {
        const first = commitResp.learned[0];
        showToast(`✨ AI đã học [${snap.contactId}]: '${first.source}' → '${first.target}'`);
      }
    } catch (_e) {}
  }

  // UI Control Listeners inside Shadow DOM
  pill.addEventListener('mousedown', (e) => e.preventDefault());
  pill.addEventListener('click', async () => {
    if (isPaused) {
      isPaused = false;
      await chrome.runtime.sendMessage({ type: 'SAVE_CONFIG', patch: { paused: false } });
      pill.dataset.state = 'idle';
      pill.querySelector('.vt-pill-text').textContent = 'ViTelex';
      requestSuggestion(true);
      return;
    }
    if (currentSuggestion && card.style.display === 'flex') {
      closeCard(true);
    } else {
      lastCheckedText = '';
      dismissedText = '';
      requestSuggestion(true);
    }
  });

  shadow.getElementById('vtCloseBtn').addEventListener('click', () => {
    if (currentSuggestion) dismissedText = currentSuggestion.rawText.trim();
    closeCard(true);
  });

  shadow.getElementById('vtDismissBtn').addEventListener('click', () => {
    if (currentSuggestion) dismissedText = currentSuggestion.rawText.trim();
    pill.dataset.state = 'idle';
    pill.querySelector('.vt-pill-text').textContent = 'Đã bỏ qua';
    closeCard(true);
  });

  shadow.getElementById('vtAcceptBtn').addEventListener('mousedown', (e) => {
    if (!isEditingCard) e.preventDefault();
  });
  shadow.getElementById('vtAcceptBtn').addEventListener('click', () => {
    if (!currentSuggestion) return;
    if (isEditingCard) {
      const customVal = shadow.getElementById('vtEditInput').value;
      applyAndCommit(customVal);
    } else {
      applyAndCommit(currentSuggestion.suggestion);
    }
  });

  shadow.getElementById('vtEditBtn').addEventListener('click', () => {
    if (!currentSuggestion) return;
    isEditingCard = !isEditingCard;
    const editWrap = shadow.getElementById('vtEditWrap');
    const editInput = shadow.getElementById('vtEditInput');
    const diffBox = shadow.getElementById('vtDiffBox');
    const acceptBtn = shadow.getElementById('vtAcceptBtn');
    const editBtn = shadow.getElementById('vtEditBtn');

    if (isEditingCard) {
      diffBox.style.display = 'none';
      editWrap.style.display = 'flex';
      editInput.value = currentSuggestion.suggestion;
      acceptBtn.textContent = '💾 Lưu & Dạy AI (Enter)';
      editBtn.textContent = 'Hủy sửa';
      schedulePositionUpdate();
      editInput.focus();
      editInput.setSelectionRange(editInput.value.length, editInput.value.length);
    } else {
      editWrap.style.display = 'none';
      diffBox.style.display = 'block';
      acceptBtn.innerHTML = '<span>Chấp nhận</span><span class="vt-kbd">Tab</span>';
      editBtn.textContent = '✏️ Sửa & Dạy AI';
      schedulePositionUpdate();
      if (activeEl) activeEl.focus();
    }
  });

  shadow.getElementById('vtEditInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      applyAndCommit(e.target.value);
    } else if (e.key === 'Escape') {
      e.preventDefault();
      closeCard(true);
    }
  });

  shadow.getElementById('vtPauseBtn').addEventListener('click', async () => {
    isPaused = true;
    await chrome.runtime.sendMessage({ type: 'SAVE_CONFIG', patch: { paused: true } });
    pill.dataset.state = 'paused';
    pill.querySelector('.vt-pill-text').textContent = 'Tạm tắt';
    closeCard(true);
    showToast('⏸ Đã tạm tắt ViTelex Grammarly (bấm lại nút tròn để bật).');
  });

  // Page Focus / Input / Keyboard Listeners
  document.addEventListener('focusin', (e) => {
    const target = e.target;
    if (host.contains(target)) return;
    if (isSupportedEditable(target)) {
      if (activeEl !== target) {
        activeEl = target;
        lastCheckedText = '';
        closeCard(false);
      }
      pill.dataset.state = isPaused ? 'paused' : 'idle';
      pill.querySelector('.vt-pill-text').textContent = isPaused ? 'Tạm tắt' : 'ViTelex';
      schedulePositionUpdate();
    }
  }, true);

  document.addEventListener('input', (e) => {
    const target = e.target;
    if (!isSupportedEditable(target)) return;
    activeEl = target;
    schedulePositionUpdate();
    if (isPaused) return;
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => requestSuggestion(false), debounceMs);
  }, true);

  document.addEventListener('keydown', (e) => {
    if (!activeEl) return;

    // Alt+S forces check OR accepts open suggestion immediately
    if (e.altKey && (e.key === 's' || e.key === 'S')) {
      e.preventDefault();
      if (currentSuggestion && card.style.display === 'flex') {
        applyAndCommit(currentSuggestion.suggestion);
      } else {
        lastCheckedText = '';
        dismissedText = '';
        requestSuggestion(true);
      }
      return;
    }

    // Tab accepts when suggestion card is visible and user is focused in activeEl
    if (
      e.key === 'Tab' &&
      !e.shiftKey &&
      !e.ctrlKey &&
      !e.altKey &&
      currentSuggestion &&
      card.style.display === 'flex' &&
      !isEditingCard &&
      document.activeElement === activeEl
    ) {
      e.preventDefault();
      e.stopPropagation();
      applyAndCommit(currentSuggestion.suggestion);
      return;
    }

    if (e.key === 'Escape' && card.style.display === 'flex') {
      if (currentSuggestion) dismissedText = currentSuggestion.rawText.trim();
      closeCard(true);
    }
  }, true);

  window.addEventListener('scroll', schedulePositionUpdate, true);
  window.addEventListener('resize', schedulePositionUpdate, true);

  // Sync config with chrome.storage
  (async () => {
    try {
      const resp = await chrome.runtime.sendMessage({ type: 'GET_CONFIG' });
      if (resp && resp.config) {
        isPaused = Boolean(resp.config.paused);
        debounceMs = Number(resp.config.debounceMs) || 600;
      }
    } catch (_e) {}
  })();

  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== 'local') return;
    if (changes.paused) {
      isPaused = Boolean(changes.paused.newValue);
      if (isPaused) {
        pill.dataset.state = 'paused';
        pill.querySelector('.vt-pill-text').textContent = 'Tạm tắt';
        closeCard(false);
      } else {
        pill.dataset.state = 'idle';
        pill.querySelector('.vt-pill-text').textContent = 'ViTelex';
      }
    }
    if (changes.debounceMs) {
      debounceMs = Number(changes.debounceMs.newValue) || 600;
    }
  });
})();

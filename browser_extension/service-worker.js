/**
 * ViTelex Grammarly — Manifest V3 Background Service Worker
 *
 * Bridges content scripts and popup to the local AI daemon (`http://127.0.0.1:8765`)
 * without triggering page CSP or HTTPS->HTTP mixed-content blocks.
 * Stores zero ephemeral state in globals — uses `chrome.storage.local`.
 */

const DEFAULT_CONFIG = {
  daemonUrl: 'http://127.0.0.1:8765',
  paused: false,
  debounceMs: 600,
  contactMode: 'auto', // 'auto' or explicit contact_id ('ban_than', 'giang_vien', ...)
  manualContact: 'ban_than',
  pausedDomains: []
};

async function getConfig() {
  const stored = await chrome.storage.local.get(Object.keys(DEFAULT_CONFIG));
  return { ...DEFAULT_CONFIG, ...stored };
}

async function callDaemon(path, method = 'GET', bodyObj = null) {
  const cfg = await getConfig();
  const base = (cfg.daemonUrl || DEFAULT_CONFIG.daemonUrl).replace(/\/+$/, '');
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8000);
  try {
    const opts = {
      method,
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal
    };
    if (bodyObj !== null) {
      opts.body = JSON.stringify(bodyObj);
    }
    const resp = await fetch(`${base}${path}`, opts);
    const data = await resp.json();
    return { ok: resp.ok, ...data };
  } catch (err) {
    return {
      ok: false,
      offline: true,
      error: err && err.name === 'AbortError'
        ? 'Quá thời gian chờ phản hồi từ Local AI Server.'
        : 'Chưa kết nối được Local AI Daemon (127.0.0.1:8765).'
    };
  } finally {
    clearTimeout(timer);
  }
}

chrome.runtime.onInstalled.addListener(async () => {
  const existing = await chrome.storage.local.get(null);
  const patch = {};
  for (const [k, v] of Object.entries(DEFAULT_CONFIG)) {
    if (existing[k] === undefined) {
      patch[k] = v;
    }
  }
  if (Object.keys(patch).length > 0) {
    await chrome.storage.local.set(patch);
  }
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  (async () => {
    try {
      if (!message || !message.type) {
        sendResponse({ ok: false, error: 'Invalid message' });
        return;
      }

      if (message.type === 'GET_CONFIG') {
        const cfg = await getConfig();
        const health = await callDaemon('/api/health', 'GET');
        sendResponse({ ok: true, config: cfg, daemon: health });
        return;
      }

      if (message.type === 'SAVE_CONFIG') {
        const patch = message.patch || {};
        await chrome.storage.local.set(patch);
        if (typeof patch.paused === 'boolean') {
          await callDaemon('/api/settings', 'POST', { paused: patch.paused });
        }
        const updated = await getConfig();
        await chrome.action.setBadgeText({ text: updated.paused ? 'OFF' : '' });
        if (updated.paused) {
          await chrome.action.setBadgeBackgroundColor({ color: '#64748b' });
        }
        sendResponse({ ok: true, config: updated });
        return;
      }

      if (message.type === 'SUGGEST_TEXT') {
        const cfg = await getConfig();
        if (cfg.paused) {
          sendResponse({ ok: true, paused: true, has_changes: false });
          return;
        }
        const host = message.hostname || '';
        if (host && Array.isArray(cfg.pausedDomains) && cfg.pausedDomains.includes(host)) {
          sendResponse({ ok: true, paused: true, has_changes: false });
          return;
        }
        const contactId = cfg.contactMode === 'manual'
          ? (cfg.manualContact || 'ban_than')
          : (message.detectedContact || cfg.manualContact || 'ban_than');

        const result = await callDaemon('/api/suggest', 'POST', {
          text: message.text || '',
          contact_id: contactId,
          external_context: message.externalContext || []
        });
        sendResponse(result);
        return;
      }

      if (message.type === 'COMMIT_FEEDBACK') {
        const cfg = await getConfig();
        const contactId = message.contactId
          || (cfg.contactMode === 'manual' ? cfg.manualContact : message.detectedContact)
          || 'ban_than';

        const result = await callDaemon('/api/commit', 'POST', {
          raw_text: message.rawText || '',
          ai_suggestion: message.aiSuggestion || '',
          user_final: message.userFinal || '',
          contact_id: contactId,
          external_context: message.externalContext || []
        });
        sendResponse(result);
        return;
      }

      if (message.type === 'GET_MEMORY') {
        const result = await callDaemon('/api/memory', 'GET');
        sendResponse(result);
        return;
      }

      sendResponse({ ok: false, error: `Unknown message type: ${message.type}` });
    } catch (err) {
      sendResponse({ ok: false, error: String(err) });
    }
  })();
  return true;
});

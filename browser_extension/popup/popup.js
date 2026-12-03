document.addEventListener('DOMContentLoaded', async () => {
  const statusLine = document.getElementById('statusLine');
  const togglePauseBtn = document.getElementById('togglePauseBtn');
  const contactMode = document.getElementById('contactMode');
  const manualContact = document.getElementById('manualContact');
  const debounceInput = document.getElementById('debounceInput');
  const debounceLabel = document.getElementById('debounceLabel');
  const memoryBox = document.getElementById('memoryBox');
  const refreshMemBtn = document.getElementById('refreshMemBtn');

  let currentPaused = false;

  function renderPauseButton(paused) {
    currentPaused = paused;
    togglePauseBtn.textContent = paused ? '⏸ Đang tắt' : '● Đang bật';
    togglePauseBtn.classList.toggle('paused', paused);
  }

  async function loadMemory() {
    const res = await chrome.runtime.sendMessage({ type: 'GET_MEMORY' });
    if (res && res.ok && res.summary) {
      memoryBox.textContent = res.summary;
    } else {
      memoryBox.textContent = 'Hãy bật Local AI Daemon (start_grammarly_suite.py) để xem bộ nhớ văn phong.';
    }
  }

  const state = await chrome.runtime.sendMessage({ type: 'GET_CONFIG' });
  if (state && state.config) {
    const cfg = state.config;
    renderPauseButton(Boolean(cfg.paused));
    contactMode.value = cfg.contactMode || 'auto';
    manualContact.value = cfg.manualContact || 'ban_than';
    debounceInput.value = String(cfg.debounceMs || 600);
    debounceLabel.textContent = `${cfg.debounceMs || 600} ms`;
  }

  if (state && state.daemon && state.daemon.ok) {
    statusLine.textContent = `● Đã kết nối (${state.daemon.model})`;
    statusLine.classList.remove('offline');
  } else {
    statusLine.textContent = '⚠ Local AI Server chưa bật (127.0.0.1:8765)';
    statusLine.classList.add('offline');
  }

  await loadMemory();

  togglePauseBtn.addEventListener('click', async () => {
    const next = !currentPaused;
    renderPauseButton(next);
    await chrome.runtime.sendMessage({ type: 'SAVE_CONFIG', patch: { paused: next } });
  });

  contactMode.addEventListener('change', async () => {
    await chrome.runtime.sendMessage({
      type: 'SAVE_CONFIG',
      patch: { contactMode: contactMode.value }
    });
  });

  manualContact.addEventListener('change', async () => {
    await chrome.runtime.sendMessage({
      type: 'SAVE_CONFIG',
      patch: { manualContact: manualContact.value }
    });
  });

  debounceInput.addEventListener('input', () => {
    debounceLabel.textContent = `${debounceInput.value} ms`;
  });

  debounceInput.addEventListener('change', async () => {
    await chrome.runtime.sendMessage({
      type: 'SAVE_CONFIG',
      patch: { debounceMs: Number(debounceInput.value) }
    });
  });

  refreshMemBtn.addEventListener('click', loadMemory);
});

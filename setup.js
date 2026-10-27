(() => {
  const css = `
  #fs-overlay{position:fixed;inset:0;z-index:99999;background:rgba(8,10,14,.82);display:flex;align-items:center;justify-content:center;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#e8eaed}
  #fs-card{width:min(640px,94vw);max-height:92vh;overflow:auto;background:#14171d;border:1px solid #2a2f3a;border-radius:14px;padding:24px;box-shadow:0 20px 60px rgba(0,0,0,.5)}
  #fs-card h2{margin:0 0 4px;font-size:20px} #fs-card h3{margin:18px 0 8px;font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:#9aa4b2}
  #fs-card p{margin:0;color:#9aa4b2} .fs-sys{display:grid;grid-template-columns:1fr 1fr;gap:4px 16px;font-size:13px}
  .fs-rt{display:flex;gap:10px;align-items:flex-start;padding:10px;border:1px solid #2a2f3a;border-radius:10px;margin-bottom:6px;cursor:pointer}
  .fs-rt.off{opacity:.5;cursor:default} .fs-rt small{display:block;color:#9aa4b2}
  .fs-tag{font-size:11px;background:#1f6feb;color:#fff;border-radius:6px;padding:1px 6px;margin-left:6px}
  #fs-card label{display:block;font-size:12px;color:#9aa4b2;margin:8px 0 3px}
  #fs-card input[type=text],#fs-card input[type=email]{width:100%;box-sizing:border-box;background:#0d1015;border:1px solid #2a2f3a;border-radius:8px;color:#e8eaed;padding:8px}
  .fs-row{display:flex;gap:10px;justify-content:flex-end;margin-top:18px;align-items:center}
  .fs-btn{background:#1f6feb;border:0;color:#fff;border-radius:8px;padding:9px 16px;cursor:pointer;font-size:14px} .fs-btn.alt{background:#2a2f3a}
  #fs-err{color:#ff7b72;font-size:13px;min-height:18px;margin-top:8px} #fs-open{position:fixed;left:12px;bottom:12px;z-index:9999;opacity:.7}`;
  const h = (tag, attrs = {}, ...kids) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) k === 'class' ? (el.className = v) : k.startsWith('on') ? el.addEventListener(k.slice(2), v) : el.setAttribute(k, v);
    for (const kid of kids.flat()) el.append(kid instanceof Node ? kid : document.createTextNode(kid ?? ''));
    return el;
  };
  const style = h('style'); style.textContent = css; document.head.append(style);
  let state = null, overlay = null;

  async function api(method, body) {
    const res = await fetch('/api/setup', { method, headers: { 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : undefined });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || ('Request failed: ' + res.status));
    return data;
  }

  function render() {
    const { detected: d, profile: p } = state;
    const s = d.system, acc = d.accounts;
    const chosen = (p && p.runtime_choice) || d.recommended;
    const rts = d.runtimes;
    const radios = rts.map(r => {
      const input = h('input', { type: 'radio', name: 'fs-rt', value: r.id });
      if (!r.available) input.disabled = true;
      if (r.id === chosen && r.available) input.checked = true;
      const models = r.models.length ? ' · ' + r.models.length + ' model(s)' : '';
      const title = h('b', {}, r.label, r.id === d.recommended ? h('span', { class: 'fs-tag' }, 'Best') : '');
      const row = h('label', { class: 'fs-rt' + (r.available ? '' : ' off') }, input, h('div', {}, title, h('small', {}, r.detail + models)));
      input.addEventListener('change', syncEndpoint);
      return row;
    });
    const f = (id, label, val, type = 'text') => [h('label', { for: id }, label), h('input', { id, type, value: val || '' })];
    const sysRows = [['OS', s.os + ' ' + s.os_version], ['Chip', s.chip || s.machine], ['Memory', s.ram_gb ? s.ram_gb + ' GB' : 'Unknown'], ['Free disk', s.disk_free_gb + ' GB'],
      ['Python', s.python], ['GPU', s.gpus.length ? s.gpus.map(g => g.name).join(', ') : (s.apple_silicon ? 'Apple GPU (Metal)' : 'None detected')]]
      .map(([k, v]) => h('div', {}, h('span', { style: 'color:#9aa4b2' }, k + ': '), v));
    const notes = [];
    if (acc.huggingface_token_found) notes.push('Hugging Face token found on this machine (not stored by Forge).');
    if (acc.ssh_key_found) notes.push('SSH key found for remote GPU training.');
    const card = h('div', { id: 'fs-card' },
      h('h2', {}, p ? 'Forge setup' : 'Welcome to Forge'),
      h('p', {}, 'Forge detected your system and picked the best runtime. Review it, then save. Settings persist across restarts.'),
      h('h3', {}, 'System'), h('div', { class: 'fs-sys' }, sysRows),
      h('h3', {}, 'Runtime'), radios,
      f('fs-endpoint', 'Endpoint (OpenAI-compatible and Ollama)', (p && p.endpoint) || ''),
      f('fs-model', 'Default model (optional)', (p && p.model) || ''),
      h('h3', {}, 'Account'),
      f('fs-name', 'Display name', (p && p.display_name) || acc.git_name || acc.os_user),
      f('fs-email', 'Email (optional)', (p && p.email) || acc.git_email, 'email'),
      f('fs-hf', 'Hugging Face username (optional)', (p && p.hf_username) || ''),
      f('fs-ssh', 'Remote GPU SSH host (optional)', (p && p.ssh_host) || ''),
      notes.length ? h('p', { style: 'margin-top:8px;font-size:12px' }, notes.join(' ')) : '',
      h('div', { id: 'fs-err' }),
      h('div', { class: 'fs-row' },
        p ? h('button', { class: 'fs-btn alt', onclick: close }, 'Cancel') : '',
        h('button', { class: 'fs-btn alt', onclick: redetect }, 'Re-detect'),
        h('button', { class: 'fs-btn', onclick: save }, p ? 'Save' : 'Finish setup')));
    overlay.replaceChildren(card);
    syncEndpoint();
  }

  const val = id => (document.getElementById(id) || {}).value || '';
  const picked = () => { const r = document.querySelector('input[name=fs-rt]:checked'); return r ? state.detected.runtimes.find(x => x.id === r.value) : null; };

  function syncEndpoint() {
    const rt = picked(), box = document.getElementById('fs-endpoint');
    if (!rt || !box) return;
    if (rt.endpoint && (!box.value || state.detected.runtimes.some(x => x.endpoint === box.value))) box.value = rt.endpoint;
    if (!rt.endpoint && !(state.profile && state.profile.endpoint)) box.value = '';
  }

  async function redetect() {
    try { state = await api('GET'); render(); } catch (e) { document.getElementById('fs-err').textContent = e.message; }
  }

  async function save() {
    const rt = picked(), err = document.getElementById('fs-err');
    if (!rt) { err.textContent = 'Choose an available runtime.'; return; }
    try {
      const out = await api('POST', { display_name: val('fs-name'), email: val('fs-email'), hf_username: val('fs-hf'), runtime: rt.runtime, runtime_choice: rt.id,
        endpoint: val('fs-endpoint') || null, model: val('fs-model'), ssh_host: val('fs-ssh') });
      state.profile = out.profile; state.completed = true;
      localStorage.setItem('forge.setup', JSON.stringify(out.profile));
      window.dispatchEvent(new CustomEvent('forge:setup', { detail: out.profile }));
      close();
    } catch (e) { err.textContent = e.message; }
  }

  function close() { if (overlay) { overlay.remove(); overlay = null; } }

  async function open() {
    if (overlay) return;
    overlay = h('div', { id: 'fs-overlay' }, h('div', { id: 'fs-card' }, 'Detecting your system…'));
    document.body.append(overlay);
    try { state = await api('GET'); render(); }
    catch (e) { overlay.firstChild.textContent = 'Setup could not load: ' + e.message; }
  }

  async function init() {
    document.body.append(h('button', { id: 'fs-open', class: 'fs-btn alt', onclick: open }, 'Setup'));
    try {
      const s = await api('GET');
      window.forgeProfile = s.profile;
      if (s.profile) localStorage.setItem('forge.setup', JSON.stringify(s.profile));
      if (!s.completed) open();
    } catch (_) { /* server unreachable; leave the UI alone */ }
  }
  document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', init) : init();
})();

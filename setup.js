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
  #fs-card input[type=text],#fs-card input[type=email],#fs-card select{width:100%;box-sizing:border-box;background:#0d1015;border:1px solid #2a2f3a;border-radius:8px;color:#e8eaed;padding:8px}
  .fs-row{display:flex;gap:10px;justify-content:flex-end;margin-top:18px;align-items:center}
  .fs-btn{background:#1f6feb;border:0;color:#fff;border-radius:8px;padding:9px 16px;cursor:pointer;font-size:14px} .fs-btn.alt{background:#2a2f3a} .fs-btn:disabled{opacity:.5;cursor:not-allowed}
  #fs-err{color:#ff7b72;font-size:13px;min-height:18px;margin-top:8px;white-space:pre-wrap} #fs-open{position:fixed;right:12px;bottom:12px;z-index:9999;opacity:.7}
  .fs-warn{border:1px solid #6b4e16;background:#241c0c;border-radius:10px;padding:12px;margin-top:10px}
  .fs-warn code{display:block;margin:8px 0;padding:6px 8px;background:#0d1015;border-radius:6px;font:12px ui-monospace,Menlo,monospace;color:#e8eaed;word-break:break-all}
  .fs-warn label.chk{display:flex;gap:8px;align-items:center;color:#e8eaed;font-size:13px;margin:10px 0 0}
  #fs-log{margin:8px 0 0;max-height:130px;overflow:auto;background:#0d1015;border-radius:6px;padding:8px;font:11px/1.5 ui-monospace,Menlo,monospace;color:#9aa4b2;white-space:pre-wrap}
  .fs-pic{display:flex;align-items:center;gap:12px;margin:6px 0 4px}
  .fs-av{width:56px;height:56px;border-radius:50%;background:#2a2f3a center/cover no-repeat;display:grid;place-items:center;font-weight:700;color:#e8eaed;flex:none}`;
  const h = (tag, attrs = {}, ...kids) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) k === 'class' ? (el.className = v) : k.startsWith('on') ? el.addEventListener(k.slice(2), v) : el.setAttribute(k, v);
    for (const kid of kids.flat()) el.append(kid instanceof Node ? kid : document.createTextNode(kid ?? ''));
    return el;
  };
  const style = h('style'); style.textContent = css; document.head.append(style);
  const theme = h('style');
  theme.textContent = `
    #fs-overlay{background:rgba(25,29,26,.38);backdrop-filter:blur(9px);padding:16px;color:#202421}
    #fs-card{width:min(760px,96vw);background:#fff;color:#202421;border:1px solid #e1e5df;border-radius:18px;padding:clamp(18px,3vw,30px);box-shadow:0 28px 90px rgba(22,27,23,.22);font:13px/1.5 -apple-system,BlinkMacSystemFont,"SF Pro Text",Inter,Segoe UI,sans-serif;letter-spacing:-.01em}
    #fs-card h2{font-size:24px;letter-spacing:-.045em;color:#202421}
    #fs-card h3{color:#858d86;margin-top:20px}
    #fs-card p{color:#737b75}
    .fs-rt{border-color:#e2e6e0;background:#fff;border-radius:11px;transition:background .16s,border-color .16s}
    .fs-rt:not(.off):hover{border-color:#bdc6bd;background:#fafbf9}
    .fs-rt input{accent-color:#c85e3e;margin-top:4px}
    .fs-rt small{color:#778079}
    .fs-tag{background:#f9ebe6;color:#a94f35}
    #fs-card label{color:#666f68}
    #fs-card input[type=text],#fs-card input[type=email],#fs-card select{background:#fcfcfb;border-color:#dfe4dc;color:#202421;min-height:38px}
    .fs-btn{background:#202421;border-radius:8px;min-height:38px;font-weight:600}
    .fs-btn.alt{background:#f4f5f2;color:#343b35;border:1px solid #e0e4de}
    .fs-btn:not(.alt):hover{background:#353b36}
    #fs-err{color:#b04739}
    .fs-warn{border-color:#f0dfca;background:#fff9f1;color:#353a35}
    .fs-warn code{background:#f2f4f0;color:#343a35}
    #fs-log{background:#f4f5f2;color:#59615a}
    .fs-av{background-color:#e9ece7;color:#4c5e50;border:1px solid #dfe4dc}
    #fs-open{right:16px;bottom:16px;opacity:1;box-shadow:0 5px 18px rgba(25,30,25,.12);border:1px solid #dce2da}
    @media(max-width:560px){#fs-card{padding:16px}.fs-sys{grid-template-columns:1fr}.fs-row{flex-wrap:wrap}.fs-row button{flex:1}.fs-pic{flex-wrap:wrap}}
  `;
  document.head.append(theme);
  const IDS = ['fs-endpoint', 'fs-model', 'fs-name', 'fs-email', 'fs-hf', 'fs-ssh'];
  let state = null, overlay = null, busy = false, draft = {}, engineChoice = 'auto', autoOn = false;

  async function api(method, body, path = '/api/setup') {
    const res = await fetch(path, { method, headers: { 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : undefined });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || ('Request failed: ' + res.status));
    return data;
  }
  const getPlan = engine => api('GET', null, '/api/setup/install-plan?engine=' + encodeURIComponent(engine));
  async function fetchState() {
    const s = await api('GET');
    s.plan = s.detected.recommended ? null : await getPlan(engineChoice).catch(() => null);
    return s;
  }

  const val = id => (document.getElementById(id) || {}).value || '';
  const dv = (id, dflt) => (id in draft ? draft[id] : dflt);
  const capture = () => { for (const id of IDS) { const el = document.getElementById(id); if (el) draft[id] = el.value; } };
  const picked = () => { const r = document.querySelector('input[name=fs-rt]:checked'); return r ? state.detected.runtimes.find(x => x.id === r.value) : null; };
  const initials = n => (n || '').trim().split(/\s+/).slice(0, 2).map(w => w[0] || '').join('').toUpperCase() || '?';
  const avatarUrl = () => '/api/profile/avatar?v=' + (localStorage.getItem('forge.avatarV') || '0');

  function paintAvatar(el, name) {
    if (!el) return;
    el.textContent = initials(name); el.style.backgroundImage = '';
    const img = new Image();
    img.onload = () => { el.style.backgroundImage = 'url("' + img.src + '")'; el.style.backgroundSize = 'cover'; el.style.backgroundPosition = 'center'; el.textContent = ''; };
    img.src = avatarUrl();
  }

  function applySidebar(p) {
    const box = document.querySelector('.sidebar .profile');
    if (!box) return;
    const name = (p && p.display_name) || '';
    const person = box.querySelector('.person');
    if (person) person.replaceChildren(name || 'Set up profile', h('br'), h('small', {}, name ? 'Local workspace' : 'Click to add your name'));
    paintAvatar(box.querySelector('.avatar'), name || '+');
    box.style.cursor = 'pointer'; box.title = 'Edit profile';
    if (!box.dataset.fs) { box.dataset.fs = '1'; box.addEventListener('click', open); }
  }

  function refreshAvatars() {
    const name = (state && state.profile && state.profile.display_name) || val('fs-name');
    paintAvatar(document.getElementById('fs-av'), name);
    applySidebar(state && state.profile);
  }

  async function uploadPhoto(file) {
    const err = document.getElementById('fs-err');
    try {
      const bmp = await createImageBitmap(file);
      const s = Math.min(bmp.width, bmp.height), c = document.createElement('canvas');
      c.width = c.height = 256;
      c.getContext('2d').drawImage(bmp, (bmp.width - s) / 2, (bmp.height - s) / 2, s, s, 0, 0, 256, 256);
      const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.88));
      const res = await fetch('/api/profile/avatar', { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || 'Upload failed.');
      localStorage.setItem('forge.avatarV', String(Date.now())); refreshAvatars();
    } catch (e) { err.textContent = 'Could not use that picture: ' + e.message; }
  }
  async function removePhoto() {
    const err = document.getElementById('fs-err');
    try {
      const res = await fetch('/api/profile/avatar', { method: 'DELETE' });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || 'Could not remove the picture.');
      localStorage.setItem('forge.avatarV', String(Date.now())); refreshAvatars();
    } catch (e) { if (err) err.textContent = e.message; }
  }

  function renderInstall() {
    const box = document.getElementById('fs-install');
    if (!box) return;
    const pl = state.plan;
    if (!pl) { box.replaceChildren(); return; }
    const opts = [['auto', 'Best for this machine'], ['ollama', 'Ollama'], ['llamacpp', 'llama.cpp']];
    if (state.detected.system.apple_silicon) opts.push(['mlx', 'MLX-LM']);
    const sel = h('select', { id: 'fs-eng' }, opts.map(([v, l]) => { const o = h('option', { value: v }, l); if (v === engineChoice) o.selected = true; return o; }));
    sel.addEventListener('change', async () => {
      engineChoice = sel.value;
      try { state.plan = await getPlan(engineChoice); } catch (e) { document.getElementById('fs-err').textContent = e.message; }
      renderInstall();
    });
    const chk = h('input', { type: 'checkbox', id: 'fs-auto' });
    chk.checked = Boolean(pl.auto && autoOn); chk.disabled = !pl.auto;
    chk.addEventListener('change', () => { autoOn = chk.checked; });
    box.replaceChildren(h('div', { class: 'fs-warn' },
      h('b', {}, 'Optional local runtime install'),
      h('p', {}, pl.auto ? 'Install ' + pl.label + ' locally during setup. Leave this unchecked to connect to a remote endpoint instead:' : pl.label + ' cannot be installed automatically on this machine. You can still connect a remote endpoint or use a detected runtime. Manual installation:'),
      h('code', {}, pl.auto ? pl.command_text : pl.manual),
      pl.note ? h('p', { style: 'font-size:12px' }, pl.note) : '',
      h('label', {}, 'Engine'), sel,
      h('label', { class: 'chk' }, chk, 'Install it automatically when I press Finish setup'),
      h('pre', { id: 'fs-log', style: 'display:none' })));
  }

  function setBusy(on) {
    busy = on;
    if (overlay) overlay.querySelectorAll('button,input,select').forEach(el => { el.disabled = on; });
  }

  async function runInstall() {
    const log = document.getElementById('fs-log');
    if (log) log.style.display = 'block';
    setBusy(true);
    try {
      const { id } = await api('POST', { engine: engineChoice }, '/api/setup/install');
      for (;;) {
        await new Promise(r => setTimeout(r, 1500));
        const j = await api('GET', null, '/api/setup/install/' + id);
        const l = document.getElementById('fs-log');
        if (l) { l.textContent = j.logs.slice(-12).join('\n'); l.scrollTop = l.scrollHeight; }
        if (j.status === 'done') return;
        if (j.status !== 'running') throw new Error(j.error || 'The install did not complete.');
      }
    } finally { setBusy(false); }
  }

  function render() {
    const { detected: d, profile: p } = state;
    const s = d.system, acc = d.accounts;
    const chosen = (p && p.runtime_choice) || d.recommended || 'cloud_endpoint';
    const radios = d.runtimes.map(r => {
      const input = h('input', { type: 'radio', name: 'fs-rt', value: r.id });
      if (!r.available) input.disabled = true;
      if (r.id === chosen && r.available) input.checked = true;
      const models = r.models.length ? ' · ' + r.models.length + ' model(s)' : '';
      const title = h('b', {}, r.label, r.id === d.recommended ? h('span', { class: 'fs-tag' }, 'Best') : '');
      input.addEventListener('change', syncEndpoint);
      return h('label', { class: 'fs-rt' + (r.available ? '' : ' off') }, input, h('div', {}, title, h('small', {}, r.detail + models)));
    });
    const f = (id, label, dflt, type = 'text') => [h('label', { for: id }, label), h('input', { id, type, value: dv(id, dflt) || '' })];
    const sysRows = [['OS', s.os + ' ' + s.os_version], ['Chip', s.chip || s.machine], ['Memory', s.ram_gb ? s.ram_gb + ' GB' : 'Unknown'], ['Free disk', s.disk_free_gb + ' GB'],
      ['Python', s.python], ['GPU', s.gpus.length ? s.gpus.map(g => g.name).join(', ') : (s.apple_silicon ? 'Apple GPU (Metal)' : 'None detected')]]
      .map(([k, v]) => h('div', {}, h('span', { style: 'color:#9aa4b2' }, k + ': '), v));
    const notes = [];
    if (acc.huggingface_token_found) notes.push('Hugging Face token found on this machine (not stored by Forge).');
    if (acc.ssh_key_found) notes.push('SSH key found for remote GPU training.');
    const name = dv('fs-name', (p && p.display_name) || acc.git_name || acc.os_user);
    const av = h('div', { class: 'fs-av', id: 'fs-av' });
    const file = h('input', { type: 'file', id: 'fs-file', accept: 'image/png,image/jpeg,image/webp', style: 'display:none' });
    file.addEventListener('change', () => { if (file.files[0]) uploadPhoto(file.files[0]); file.value = ''; });
    const card = h('div', { id: 'fs-card' },
      h('h2', {}, p ? 'Forge setup' : 'Welcome to Forge'),
      h('p', {}, 'Forge detected your system and picked the best runtime. Review it, then save. Settings persist across restarts.'),
      h('h3', {}, 'System'), h('div', { class: 'fs-sys' }, sysRows),
      h('h3', {}, 'Runtime'), radios,
      h('div', { id: 'fs-install' }),
      f('fs-endpoint', 'Endpoint (OpenAI-compatible and Ollama)', (p && p.endpoint) || ''),
      f('fs-model', 'Default model (optional)', (p && p.model) || ''),
      h('h3', {}, 'Profile'),
      h('div', { class: 'fs-pic' }, av, h('button', { class: 'fs-btn alt', onclick: () => file.click() }, 'Upload photo'), h('button', { class: 'fs-btn alt', onclick: removePhoto }, 'Remove'), file),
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
    paintAvatar(av, name);
    renderInstall();
    syncEndpoint();
  }

  function syncEndpoint() {
    const rt = picked(), box = document.getElementById('fs-endpoint');
    if (!rt || !box) return;
    if (rt.endpoint && (!box.value || state.detected.runtimes.some(x => x.endpoint === box.value))) box.value = rt.endpoint;
    if (!rt.endpoint && !(state.profile && state.profile.endpoint)) box.value = '';
  }

  async function redetect() {
    if (busy) return;
    capture();
    try { state = Object.assign(state, await fetchState()); render(); } catch (e) { document.getElementById('fs-err').textContent = e.message; }
  }

  async function save() {
    if (busy) return;
    capture();
    const err = document.getElementById('fs-err');
    err.textContent = '';
    let rt = picked();
    const installToggle = document.getElementById('fs-auto');
    if (state.plan && state.plan.auto && installToggle && installToggle.checked) {
      try { await runInstall(); state = Object.assign(state, await fetchState()); render(); rt = picked(); }
      catch (e) { document.getElementById('fs-err').textContent = e.message; return; }
      if (!rt || rt.id === 'cloud_endpoint') { document.getElementById('fs-err').textContent = 'Installation finished, but no local runtime was detected. Start the engine if needed, then press Re-detect, or configure a remote endpoint.'; return; }
    }
    if (!rt) { err.textContent = 'Choose an available runtime, or let Forge install one.'; return; }
    try {
      const out = await api('POST', { display_name: val('fs-name'), email: val('fs-email'), hf_username: val('fs-hf'), runtime: rt.runtime, runtime_choice: rt.id,
        endpoint: val('fs-endpoint') || null, model: val('fs-model'), ssh_host: val('fs-ssh') });
      state.profile = out.profile; state.completed = true;
      localStorage.setItem('forge.setup', JSON.stringify(out.profile));
      window.forgeProfile = out.profile;
      applySidebar(out.profile);
      window.dispatchEvent(new CustomEvent('forge:setup', { detail: out.profile }));
      close();
    } catch (e) { err.textContent = e.message; }
  }

  function close() { if (busy) return; if (overlay) { overlay.remove(); overlay = null; } draft = {}; }

  async function open() {
    if (overlay) return;
    overlay = h('div', { id: 'fs-overlay' }, h('div', { id: 'fs-card' }, 'Detecting your system…'));
    document.body.append(overlay);
    try { state = await fetchState(); render(); }
    catch (e) { overlay.firstChild.textContent = 'Setup could not load: ' + e.message; }
  }

  async function init() {
    let cached = null;
    try { cached = JSON.parse(localStorage.getItem('forge.setup') || 'null'); } catch (_) { /* ignore */ }
    applySidebar(cached);
    document.body.append(h('button', { id: 'fs-open', class: 'fs-btn alt', onclick: open }, 'Setup'));
    try {
      const s = await api('GET');
      window.forgeProfile = s.profile;
      if (s.profile) localStorage.setItem('forge.setup', JSON.stringify(s.profile)); else localStorage.removeItem('forge.setup');
      applySidebar(s.profile);
      if (s.profile) window.dispatchEvent(new CustomEvent('forge:setup', { detail: s.profile }));
      if (!s.completed) open();
    } catch (_) { /* server unreachable; leave the UI alone */ }
  }
  document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', init) : init();
})();

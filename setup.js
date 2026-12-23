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
    .fs-tag{background:#e8f0fc;color:#2f5fb8}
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
  theme.textContent += `
    #fs-card .fs-intro{font-size:13px;line-height:1.55;color:#727b73;max-width:58ch;margin:6px 0 0}
    .fs-steps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:23px 0 20px}
    .fs-step{display:flex;gap:9px;align-items:center;border:1px solid #e6e9e3;background:#fafbf9;border-radius:10px;padding:10px 11px;min-width:0}
    .fs-step.active{border-color:#aeb9ae;background:#f2f5f0}
    .fs-step.done .fs-step-number{background:#e3eee5;color:#3d7150}
    .fs-step-number{width:26px;height:26px;border-radius:50%;background:#ecefea;color:#687269;display:grid;place-items:center;font-size:11px;font-weight:700;flex:none}
    .fs-step.active .fs-step-number{background:#222923;color:#fff}
    .fs-step-copy{min-width:0}
    .fs-step-copy b{display:block;font-size:11px;color:#2c332d}
    .fs-step-copy small{display:block;font-size:10px;color:#858d85;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    .fs-panel{min-height:260px}
    .fs-panel[hidden]{display:none}
    .fs-panel h3:first-child{margin-top:0}
    .fs-system-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin-top:12px}
    .fs-system-item{background:#f7f8f5;border:1px solid #ebeee8;border-radius:9px;padding:10px 11px;min-width:0}
    .fs-system-item small{display:block;color:#929a92;font-size:10px;margin-bottom:3px}
    .fs-system-item b{display:block;color:#374037;font-size:12px;font-weight:600;overflow-wrap:anywhere}
    .fs-detected-note{display:flex;align-items:flex-start;gap:9px;background:#eff5ef;border:1px solid #dce9dc;color:#426347;border-radius:10px;padding:11px 12px;font-size:12px;margin:12px 0}
    .fs-detected-note span{display:block;color:#66776a;font-size:11px;margin-top:2px}
    .fs-profile-card{display:flex;align-items:center;gap:13px;background:#f8f9f6;border:1px solid #e8ebe5;padding:13px;border-radius:12px;margin-bottom:18px}
    .fs-profile-card .fs-av{width:58px;height:58px}
    .fs-profile-overview{flex:1;min-width:0}
    .fs-profile-overview b{display:block;color:#2d342d;font-size:14px;overflow-wrap:anywhere}
    .fs-profile-overview small{display:block;margin-top:3px;color:#858d85;font-size:11px}
    .fs-profile-status{font-size:10px;color:#5f7863;background:#e7f1e7;border-radius:99px;padding:5px 8px;white-space:nowrap}
    .fs-footer{display:flex;align-items:center;gap:8px;border-top:1px solid #edf0ea;margin-top:20px;padding-top:15px}
    .fs-footer .fs-spacer{flex:1}
    .fs-step-help{color:#8b938b;font-size:10px;margin-right:auto}
    #fs-back[hidden],#fs-next[hidden],#fs-finish[hidden]{display:none}
    .fs-field-note{margin-top:5px;color:#8b938b;font-size:10px;line-height:1.45}
    @media(max-width:600px){.fs-steps{gap:5px}.fs-step{padding:8px 5px;gap:6px;justify-content:center}.fs-step-copy small{display:none}.fs-step-number{width:23px;height:23px}.fs-system-grid{grid-template-columns:1fr}.fs-panel{min-height:220px}.fs-profile-status{display:none}.fs-footer{flex-wrap:wrap}.fs-step-help{width:100%;order:3}}
  `;
  document.head.append(theme);
  const IDS = ['fs-endpoint', 'fs-model', 'fs-name', 'fs-email', 'fs-hf', 'fs-ssh'];
  let state = null, overlay = null, busy = false, draft = {}, engineChoice = 'auto', autoOn = false, currentStep = 0;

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
    box.style.cursor = 'pointer'; box.title = 'Edit profile'; box.setAttribute('role', 'button'); box.setAttribute('tabindex', '0'); box.setAttribute('aria-label', 'Edit local Forge profile');
    if (!box.dataset.fs) { box.dataset.fs = '1'; box.addEventListener('click', open); box.addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); open(); } }); }
  }

  function refreshAvatars() {
    const name = (state && state.profile && state.profile.display_name) || val('fs-name');
    paintAvatar(document.getElementById('fs-av'), name);
    paintAvatar(document.getElementById('fs-profile-avatar-preview'), name);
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
    const system = d.system, accounts = d.accounts;
    const chosen = (p && p.runtime_choice) || d.recommended || 'cloud_endpoint';
    const radios = d.runtimes.map(r => {
      const input = h('input', { type: 'radio', name: 'fs-rt', value: r.id });
      if (!r.available) input.disabled = true;
      if (r.id === chosen && r.available) input.checked = true;
      const models = r.models.length ? ' · ' + r.models.length + ' model(s)' : '';
      const title = h('b', {}, r.label, r.id === d.recommended ? h('span', { class: 'fs-tag' }, 'Recommended') : '');
      input.addEventListener('change', syncEndpoint);
      return h('label', { class: 'fs-rt' + (r.available ? '' : ' off') }, input, h('div', {}, title, h('small', {}, r.detail + models)));
    });
    const field = (id, label, dflt, type = 'text', autocomplete = 'off') => [
      h('label', { for: id }, label),
      h('input', { id, type, value: dv(id, dflt) || '', autocomplete })
    ];
    const sysRows = [
      ['Operating system', system.os + ' ' + system.os_version],
      ['Processor', system.chip || system.machine],
      ['Memory', system.ram_gb ? system.ram_gb + ' GB RAM' : 'Not detected'],
      ['Free storage', system.disk_free_gb + ' GB'],
      ['Python', system.python],
      ['GPU', system.gpus.length ? system.gpus.map(g => g.name).join(', ') : (system.apple_silicon ? 'Apple GPU · Metal' : 'No dedicated GPU detected')]
    ];
    const sysGrid = h('div', { class: 'fs-system-grid' }, sysRows.map(([label, value]) =>
      h('div', { class: 'fs-system-item' }, h('small', {}, label), h('b', {}, String(value || 'Not detected')))
    ));
    const notes = [];
    if (accounts.huggingface_token_found) notes.push('A Hugging Face token is available on this machine; Forge does not copy it into your profile.');
    if (accounts.ssh_key_found) notes.push('An SSH key is available for remote GPU training.');
    const detectedNote = d.recommended
      ? h('div', { class: 'fs-detected-note' }, h('span', {}, '✓'), h('div', {}, h('b', {}, 'A runtime is ready'), h('span', {}, 'Forge found a working option. You can accept the recommendation or choose another detected runtime.')))
      : h('div', { class: 'fs-detected-note' }, h('span', {}, 'i'), h('div', {}, h('b', {}, 'No runtime was detected yet'), h('span', {}, 'Connect an existing OpenAI-compatible endpoint, or optionally install a supported local runtime in the next step.')));
    const name = dv('fs-name', (p && p.display_name) || accounts.git_name || accounts.os_user);
    const avatar = h('div', { class: 'fs-av', id: 'fs-av' });
    const profileAvatar = h('div', { class: 'fs-av', id: 'fs-profile-avatar-preview' });
    const file = h('input', { type: 'file', id: 'fs-file', accept: 'image/png,image/jpeg,image/webp', style: 'display:none' });
    file.addEventListener('change', () => { if (file.files[0]) uploadPhoto(file.files[0]); file.value = ''; });
    const avatarActions = h('div', { class: 'fs-pic' },
      avatar,
      h('div', {}, h('button', { class: 'fs-btn alt', type: 'button', onclick: () => file.click() }, 'Change photo'),
        h('button', { class: 'fs-btn alt', type: 'button', onclick: removePhoto, style: 'margin-left:6px' }, 'Remove photo'),
        h('div', { class: 'fs-field-note' }, 'PNG, JPEG, or WebP · maximum 1.5 MB')));
    const steps = h('div', { class: 'fs-steps', role: 'list', 'aria-label': 'Setup steps' },
      [
        ['Runtime', 'Choose an engine'],
        ['Connection', 'Model defaults'],
        ['Profile', 'Personalize Forge']
      ].map(([label, detail], i) => h('div', { class: 'fs-step', 'data-step': String(i), role: 'listitem' },
        h('span', { class: 'fs-step-number', 'data-step-number': String(i) }, String(i + 1)),
        h('span', { class: 'fs-step-copy' }, h('b', {}, label), h('small', {}, detail))
      )));
    const runtimePanel = h('section', { class: 'fs-panel', 'data-panel': '0' },
      h('h3', {}, 'Welcome to Forge'),
      h('p', { class: 'fs-intro' }, 'Forge checks your machine first, then helps you choose where models should run. Your profile and settings stay on this computer.'),
      sysGrid,
      detectedNote,
      h('h3', {}, 'Choose your inference runtime'),
      h('p', { class: 'fs-intro' }, 'The runtime is the engine that loads a model and generates responses.'),
      ...radios
    );
    const connectionPanel = h('section', { class: 'fs-panel', 'data-panel': '1' },
      h('h3', {}, 'Connection and model defaults'),
      h('p', { class: 'fs-intro' }, 'Set a default model and connection. You can change runtime and inference settings later in Forge.'),
      h('div', { id: 'fs-install' }),
      ...field('fs-endpoint', 'Endpoint URL', (p && p.endpoint) || '', 'text', 'url'),
      h('div', { class: 'fs-field-note' }, 'Used for OpenAI-compatible or Ollama-compatible endpoints. A local endpoint may already be filled in for you. API keys are configured separately in Run settings.'),
      ...field('fs-model', 'Default model ID or path (optional)', (p && p.model) || ''),
      ...field('fs-ssh', 'Remote GPU SSH host (optional)', (p && p.ssh_host) || '')
    );
    const existingName = (p && p.display_name) || accounts.git_name || accounts.os_user || '';
    const profilePanel = h('section', { class: 'fs-panel', 'data-panel': '2' },
      h('h3', {}, p ? 'Your local profile' : 'Create your local profile'),
      h('p', { class: 'fs-intro' }, 'Choose how Forge identifies this workspace. These details personalize the app; they do not create an online account or secure the workspace from other users of this computer.'),
      h('div', { class: 'fs-profile-card' }, profileAvatar,
        h('div', { class: 'fs-profile-overview' }, h('b', { id: 'fs-preview-name' }, name || 'Your name'), h('small', { id: 'fs-preview-email' }, dv('fs-email', (p && p.email) || accounts.git_email) || 'No email added')),
        h('span', { class: 'fs-profile-status' }, p ? 'Saved profile' : 'New profile')),
      avatarActions,
      ...field('fs-name', 'Display name', existingName, 'text', 'name'),
      ...field('fs-email', 'Email (optional)', (p && p.email) || accounts.git_email, 'email', 'email'),
      ...field('fs-hf', 'Hugging Face username (optional)', (p && p.hf_username) || ''),
      notes.length ? h('p', { style: 'margin-top:12px;font-size:11px' }, notes.join(' ')) : '',
      h('div', { class: 'fs-field-note' }, 'Profile data is saved locally. API keys and access tokens are not stored in the profile.')
    );
    const error = h('div', { id: 'fs-err', role: 'alert', 'aria-live': 'polite' });
    const footer = h('div', { class: 'fs-footer' },
      h('span', { id: 'fs-step-help', class: 'fs-step-help' }, 'Step 1 of 3'),
      h('span', { class: 'fs-spacer' }),
      h('button', { id: 'fs-cancel', class: 'fs-btn alt', type: 'button', onclick: close }, 'Cancel'),
      h('button', { id: 'fs-back', class: 'fs-btn alt', type: 'button', onclick: previousStep }, 'Back'),
      h('button', { id: 'fs-next', class: 'fs-btn', type: 'button', onclick: nextStep }, 'Continue →'),
      h('button', { id: 'fs-finish', class: 'fs-btn', type: 'button', onclick: save }, p ? 'Save profile' : 'Finish setup')
    );
    const card = h('div', { id: 'fs-card' },
      h('div', { style: 'display:flex;align-items:center;gap:12px' },
        h('div', { style: 'width:38px;height:38px;background:#f0f2ed;border:1px solid #e3e7df;border-radius:11px;display:grid;place-items:center;font-size:19px;color:#4c5d4d' }, 'F'),
        h('div', {}, h('h2', {}, p ? 'Profile & setup' : 'Set up Forge'), h('p', { class: 'fs-intro' }, p ? 'Update your defaults or profile details. Existing datasets and jobs are left untouched.' : 'A short guided setup to get your model workspace ready.'))
      ),
      steps,
      runtimePanel,
      connectionPanel,
      profilePanel,
      error,
      footer
    );
    overlay.replaceChildren(card);
    const preview = document.getElementById('fs-preview-name');
    const previewEmail = document.getElementById('fs-preview-email');
    const profileName = document.getElementById('fs-name');
    const profileEmail = document.getElementById('fs-email');
    if (profileName) profileName.addEventListener('input', () => { if (preview) preview.textContent = profileName.value.trim() || 'Your name'; });
    if (profileEmail) profileEmail.addEventListener('input', () => { if (previewEmail) previewEmail.textContent = profileEmail.value.trim() || 'No email added'; });
    paintAvatar(avatar, name);
    paintAvatar(profileAvatar, name);
    renderInstall();
    syncEndpoint();
    showStep(currentStep);
    const activePanel = overlay.querySelector('[data-panel="' + currentStep + '"]');
    const focusTarget = currentStep === 0
      ? activePanel && activePanel.querySelector('input[name="fs-rt"]:checked')
      : activePanel && activePanel.querySelector(currentStep === 1 ? 'input' : '#fs-name');
    if (focusTarget) focusTarget.focus({ preventScroll: true });
  }

  function showStep(step) {
    currentStep = Math.max(0, Math.min(2, Number(step) || 0));
    if (!overlay) return;
    overlay.querySelectorAll('[data-panel]').forEach(panel => { panel.hidden = Number(panel.dataset.panel) !== currentStep; });
    overlay.querySelectorAll('.fs-step').forEach((item, i) => {
      item.classList.toggle('active', i === currentStep);
      item.classList.toggle('done', i < currentStep);
      item.setAttribute('aria-current', i === currentStep ? 'step' : 'false');
      const number = item.querySelector('[data-step-number]');
      if (number) number.textContent = i < currentStep ? '✓' : String(i + 1);
    });
    const back = document.getElementById('fs-back'), next = document.getElementById('fs-next'), finish = document.getElementById('fs-finish');
    if (back) back.hidden = currentStep === 0;
    if (next) next.hidden = currentStep === 2;
    if (finish) finish.hidden = currentStep !== 2;
    const help = document.getElementById('fs-step-help');
    if (help) help.textContent = 'Step ' + (currentStep + 1) + ' of 3';
    if (currentStep === 2) {
      const name = document.getElementById('fs-name');
      if (name) name.focus({ preventScroll: true });
    }
  }

  function nextStep() {
    if (busy) return;
    capture();
    const error = document.getElementById('fs-err');
    if (error) error.textContent = '';
    if (currentStep === 0 && !picked()) {
      if (error) error.textContent = 'Choose a detected runtime, or continue with the remote endpoint option.';
      return;
    }
    if (currentStep === 1) {
      const rt = picked();
      if (rt && rt.runtime === 'openai_compatible' && !val('fs-endpoint').trim()) {
        if (error) error.textContent = 'Enter the endpoint URL for this runtime, or go back and choose a detected local runtime.';
        const endpoint = document.getElementById('fs-endpoint');
        if (endpoint) endpoint.focus();
        return;
      }
    }
    showStep(currentStep + 1);
  }

  function previousStep() {
    if (busy) return;
    capture();
    const error = document.getElementById('fs-err');
    if (error) error.textContent = '';
    showStep(currentStep - 1);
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
      try { localStorage.setItem('forge.setup', JSON.stringify(out.profile)); } catch (_) { /* Server-side profile remains authoritative if browser storage is unavailable. */ }
      window.forgeProfile = out.profile;
      applySidebar(out.profile);
      window.dispatchEvent(new CustomEvent('forge:setup', { detail: out.profile }));
      close();
    } catch (e) { err.textContent = e.message; }
  }

  function close() { if (busy) return; if (overlay) { overlay.remove(); overlay = null; } draft = {}; }

  async function open() {
    if (overlay) return;
    currentStep = state && state.profile ? 2 : 0;
    overlay = h('div', { id: 'fs-overlay' }, h('div', { id: 'fs-card' }, 'Detecting your system…'));
    document.body.append(overlay);
    try { state = await fetchState(); render(); }
    catch (e) { overlay.firstChild.textContent = 'Setup could not load: ' + e.message; }
  }

  async function init() {
    let cached = null;
    try { cached = JSON.parse(localStorage.getItem('forge.setup') || 'null'); } catch (_) { /* ignore */ }
    applySidebar(cached);
    document.body.append(h('button', { id: 'fs-open', class: 'fs-btn alt', type: 'button', 'aria-label': 'Open profile and setup settings', onclick: open }, 'Profile & setup'));
    try {
      const s = await api('GET');
      window.forgeProfile = s.profile;
      if (s.profile) localStorage.setItem('forge.setup', JSON.stringify(s.profile)); else localStorage.removeItem('forge.setup');
      applySidebar(s.profile);
      if (s.profile) window.dispatchEvent(new CustomEvent('forge:setup', { detail: s.profile }));
      // Startup no longer opens this menu; it opens from the "Profile & setup" button.
    } catch (_) { /* server unreachable; leave the UI alone */ }
  }
  document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', init) : init();
})();

/* Forge workspace refresh: compact shell, quick navigation, and easier dataset intake. */
(function () {
  "use strict";
  if (window.__forgeWorkspaceRefresh) return;
  window.__forgeWorkspaceRefresh = true;

  var $ = function (selector, root) { return (root || document).querySelector(selector); };
  var $$ = function (selector, root) { return Array.prototype.slice.call((root || document).querySelectorAll(selector)); };
  var style = document.createElement("style");
  style.id = "forge-workspace-refresh-css";
  style.textContent = `
    :root { --fw-bg:#f5f6f3; --fw-panel:#fff; --fw-border:#e4e8e1; --fw-text:#222823; --fw-muted:#7d877f; --fw-accent:#467b55; --fw-soft:#f1f4ef; }
    body { background:var(--fw-bg); color:var(--fw-text); }
    .app { grid-template-columns:216px minmax(0,1fr); }
    .titlebar { gap:8px; padding:0 14px; background:rgba(248,249,246,.96); backdrop-filter:blur(14px); }
    .titlebar .title { text-align:left; flex:0 0 auto; margin:0 3px 0 2px; color:#333b35; font-size:12px; }
    .forge-page-label { color:#9aa29b; font-size:11px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .forge-shell-btn { height:28px; min-width:29px; padding:0 8px; display:inline-flex; align-items:center; justify-content:center; gap:7px; border:1px solid transparent; border-radius:7px; background:transparent; color:#68736b; font-size:10px; font-weight:600; }
    .forge-shell-btn:hover { background:#eef1ec; border-color:#e2e7df; color:#2e3930; }
    .forge-shell-btn svg { width:15px; height:15px; stroke:currentColor; fill:none; stroke-width:1.8; }
    .forge-quick-open { border-color:#e3e7e0; background:#fff; color:#788178; margin-left:9px; }
    .forge-quick-open kbd { font:9px ui-monospace,monospace; color:#9aa29a; border:1px solid #e6e9e4; border-radius:4px; padding:1px 4px; }
    .sidebar { padding:16px 11px; background:#fafbf9; }
    .brand { padding:2px 9px 18px; }
    .nav-label { padding-top:10px; }
    .nav { gap:2px; }
    .nav button { min-height:34px; padding:8px 10px; border-radius:7px; font-size:11px; }
    .nav button.active { background:#e9eee8; color:#253329; }
    main { max-width:1500px; padding:27px clamp(18px,3.4vw,46px) 45px; }
    .page-head { margin-bottom:18px; }
    .eyebrow { margin-bottom:7px; font-size:9px; }
    .page h1 { font-size:27px; letter-spacing:-.055em; }
    .sub { max-width:76ch; font-size:11px; line-height:1.5; margin-top:6px; }
    .grid { gap:12px; }
    .card { border-color:var(--fw-border); border-radius:11px; box-shadow:0 1px 2px #171d1708; }
    .card-head { padding:13px 15px; }
    .form-card { padding:15px; }
    .form-title,.card-title { font-size:11px; }
    .form-copy,.card-sub { font-size:9.5px; line-height:1.5; }
    .field { margin-bottom:10px; }
    .field label { margin-bottom:5px; font-size:9.5px; }
    .input,.select { height:33px; border-radius:7px; padding:0 9px; font-size:10.5px; }
    textarea { border-radius:7px; font-size:11px; }
    .btn { min-height:31px; padding:6px 10px; border-radius:7px; font-size:10px; }
    .tag { padding:4px 7px; font-size:9px; }
    .status-card { padding:10px 13px; margin-bottom:12px; border-radius:9px; }
    .status-title { font-size:10px; }
    .status-detail { font-size:9px; }
    .steps { gap:6px; margin:0 0 16px; }
    .step { min-width:0; gap:6px; font-size:9px; padding:6px 8px; border:1px solid #e7ebe5; border-radius:8px; background:#fafbf9; }
    .step:not(:last-child):after { display:none; }
    .step b { width:19px; height:19px; flex:none; font-size:9px; }
    .step.active { color:#253329; border-color:#cbd8cb; background:#f0f5ef; }
    .step.active b { background:#344c39; border-color:#344c39; }
    .step.completed { border-color:#d5e5d6; background:#f4f8f3; }
    .dataset-drop { min-height:72px; margin:9px 15px 12px; border-radius:8px; gap:3px; }
    .dataset-drop strong { font-size:10px; }
    .dataset-drop span { font-size:9px; }
    .dataset-drop.drag-over { border-color:#6d9875; background:#f0f6ef; color:#47734e; box-shadow:inset 0 0 0 1px #6d9875; }
    .dataset-list { padding:0 15px 14px; gap:6px; }
    .dataset-row { padding:8px 9px; border-radius:7px; }
    .metric-grid { gap:9px; margin-bottom:12px; }
    .metric { padding:11px 13px; }
    .metric-value { font-size:19px; margin-top:5px; }
    .monitor { padding:13px 15px; }
    .run-list { padding:0 14px 13px; }
    .run-row { padding:8px; }
    .chat-side { padding:12px 10px; }
    .chat-top { height:43px; }
    .chat-body { padding-top:20px; }
    .composer-wrap { padding-bottom:11px; }
    .benchmark-grid { gap:7px; margin:10px 0 14px; }
    .benchmark-option { min-height:90px; padding:9px; border-radius:8px; }
    .benchmark-option strong { font-size:10px; }
    .benchmark-option span { font-size:8.5px; }
    .modal { padding:17px; border-radius:11px; }
    .page-run .chat-card { border-radius:0; }
    .forge-sidebar-backdrop { display:none; }
    .app.forge-sidebar-collapsed { grid-template-columns:66px minmax(0,1fr) !important; }
    .forge-sidebar-collapsed .sidebar { padding:16px 7px; }
    .forge-sidebar-collapsed .brand { justify-content:center; padding:2px 0 18px; }
    .forge-sidebar-collapsed .brand > div,.forge-sidebar-collapsed .nav-label,.forge-sidebar-collapsed .nav .number,.forge-sidebar-collapsed .profile .person { display:none !important; }
    .forge-sidebar-collapsed .nav button { justify-content:center; padding:9px 0; gap:0; font-size:0; }
    .forge-sidebar-collapsed .nav svg { width:18px; height:18px; }
    .forge-sidebar-collapsed .profile { justify-content:center; padding:12px 0 2px; }
    .forge-command-overlay { position:fixed; inset:0; z-index:1000; display:flex; justify-content:center; align-items:flex-start; padding:min(14vh,110px) 16px 20px; background:#161d17a6; backdrop-filter:blur(5px); }
    .forge-command-overlay[hidden] { display:none; }
    .forge-command-panel { width:min(560px,100%); max-height:min(620px,76vh); overflow:hidden; display:flex; flex-direction:column; background:#fff; border:1px solid #e0e6de; border-radius:13px; box-shadow:0 24px 70px #10181040; }
    .forge-command-search { display:flex; align-items:center; gap:10px; padding:14px 16px; border-bottom:1px solid #edf0eb; }
    .forge-command-search svg { width:17px; height:17px; stroke:#89938a; fill:none; stroke-width:1.8; flex:none; }
    .forge-command-search input { width:100%; border:0; outline:0; box-shadow:none; background:transparent; color:#263028; font-size:13px; }
    .forge-command-search kbd { flex:none; color:#919a91; border:1px solid #e4e9e2; border-radius:5px; padding:2px 5px; font:9px ui-monospace,monospace; }
    .forge-command-results { overflow:auto; padding:7px; }
    .forge-command-group { padding:7px 8px 5px; color:#9aa39a; font-size:9px; font-weight:700; letter-spacing:.1em; text-transform:uppercase; }
    .forge-command-item { width:100%; display:flex; align-items:center; gap:10px; border:0; border-radius:7px; background:#fff; padding:9px 10px; text-align:left; color:#364038; }
    .forge-command-item:hover,.forge-command-item[aria-selected="true"] { background:#f0f4ef; }
    .forge-command-icon { width:25px; height:25px; display:grid; place-items:center; border:1px solid #e6ebe4; border-radius:7px; color:#718074; font-size:11px; flex:none; }
    .forge-command-copy { flex:1; min-width:0; }
    .forge-command-copy strong { display:block; font-size:10.5px; font-weight:650; }
    .forge-command-copy small { display:block; color:#929b92; font-size:9px; margin-top:2px; }
    .forge-command-key { color:#a1aaa1; font:9px ui-monospace,monospace; }
    .forge-command-empty { padding:20px 12px; text-align:center; color:#8b958b; font-size:11px; }
    .forge-command-footer { display:flex; gap:13px; padding:9px 14px; border-top:1px solid #edf0eb; color:#99a199; font-size:9px; }
    .forge-command-footer kbd { border:1px solid #e4e9e2; border-radius:4px; padding:1px 4px; color:#737e74; font:9px ui-monospace,monospace; }
    @media(max-width:900px) {
      .app { grid-template-columns:205px minmax(0,1fr); }
      main { padding:23px 20px 38px; }
      .steps { gap:5px; }
      .step { padding:6px 5px; }
    }
    @media(max-width:640px) {
      .app { grid-template-columns:minmax(0,1fr); }
      .sidebar { width:220px; padding:15px 11px; }
      .app.forge-sidebar-collapsed { grid-template-columns:minmax(0,1fr) !important; }
      .forge-sidebar-collapsed .sidebar { padding:15px 11px; }
      .forge-sidebar-collapsed .brand { justify-content:flex-start; padding:2px 9px 18px; }
      .forge-sidebar-collapsed .brand > div,.forge-sidebar-collapsed .nav-label,.forge-sidebar-collapsed .nav .number,.forge-sidebar-collapsed .profile .person { display:initial !important; }
      .forge-sidebar-collapsed .nav button { justify-content:flex-start; padding:8px 10px; gap:10px; font-size:11px; }
      .forge-sidebar-collapsed .nav svg { width:15px; height:15px; }
      .forge-sidebar-backdrop.visible { display:block; position:fixed; inset:40px 0 0; z-index:7; border:0; background:#18201945; }
      .titlebar { padding:0 8px; gap:5px; }
      .titlebar .title { font-size:11px; }
      .forge-page-label { display:none; }
      .forge-quick-open { display:none; }
      .update-control { gap:4px; max-width:calc(100% - 85px); }
      .update-status { max-width:78px; font-size:9px; }
      .update-btn { padding:5px 6px; font-size:9px; }
      main { padding:20px 13px 32px; }
      .page h1 { font-size:24px; }
      .page-head { gap:11px; }
      .page-head .button-row { width:100%; }
      .steps { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:4px; }
      .step { flex-direction:column; justify-content:center; gap:4px; padding:6px 2px; font-size:8px; text-align:center; }
      .step b { width:18px; height:18px; }
      .status-card { align-items:center; }
      .dataset-drop { margin-left:11px; margin-right:11px; }
      .dataset-list { padding-left:11px; padding-right:11px; }
      .forge-command-overlay { padding:10vh 10px 14px; }
      .forge-command-footer { justify-content:space-between; gap:6px; }
    }
    @media(prefers-reduced-motion:reduce) { .sidebar,.page,.forge-shell-btn { transition:none !important; animation:none !important; } }
  `;
  document.head.appendChild(style);

  function boot() {
    var app = $(".app"), sidebar = $("#sidebar"), topbar = $(".titlebar");
    if (!app || !sidebar || !topbar) return;
    try {
      if (window.innerWidth > 640 && localStorage.getItem("forge.sidebarCollapsed") === "1") app.classList.add("forge-sidebar-collapsed");
    } catch (_) {}

    var toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "forge-shell-btn";
    toggle.id = "forgeNavToggle";
    toggle.setAttribute("aria-label", "Toggle navigation");
    toggle.setAttribute("aria-controls", "sidebar");
    toggle.setAttribute("aria-expanded", "true");
    toggle.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="4" width="17" height="16" rx="2"/><path d="M9 4v16"/></svg>';
    topbar.insertBefore(toggle, topbar.firstChild);

    var title = $(".title", topbar);
    var pageLabel = document.createElement("span");
    pageLabel.className = "forge-page-label";
    pageLabel.textContent = "· Prepare";
    if (title) title.insertAdjacentElement("afterend", pageLabel);

    var quick = document.createElement("button");
    quick.type = "button";
    quick.className = "forge-shell-btn forge-quick-open";
    quick.id = "forgeQuickOpen";
    quick.setAttribute("aria-haspopup", "dialog");
    quick.setAttribute("aria-controls", "forgeCommandOverlay");
    quick.setAttribute("aria-keyshortcuts", "Meta+K Control+K");
    quick.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.8" cy="10.8" r="6.3"/><path d="m16 16 4 4"/></svg><span>Quick open</span><kbd>⌘ K</kbd>';
    (pageLabel || title || toggle).insertAdjacentElement("afterend", quick);

    var backdrop = document.createElement("button");
    backdrop.type = "button";
    backdrop.className = "forge-sidebar-backdrop";
    backdrop.setAttribute("aria-label", "Close navigation");
    sidebar.insertAdjacentElement("afterend", backdrop);

    function isMobile() { return window.matchMedia("(max-width: 640px)").matches; }
    function closeMobileNav() {
      sidebar.classList.remove("open");
      backdrop.classList.remove("visible");
      toggle.setAttribute("aria-expanded", isMobile() && !sidebar.classList.contains("open") ? "false" : (app.classList.contains("forge-sidebar-collapsed") ? "false" : "true"));
    }
    function setCollapsed(value) {
      app.classList.toggle("forge-sidebar-collapsed", !!value);
      try { localStorage.setItem("forge.sidebarCollapsed", value ? "1" : "0"); } catch (_) {}
      toggle.setAttribute("aria-expanded", value ? "false" : "true");
      toggle.title = value ? "Expand navigation" : "Collapse navigation";
    }
    toggle.addEventListener("click", function () {
      if (isMobile()) {
        var open = !sidebar.classList.contains("open");
        sidebar.classList.toggle("open", open);
        backdrop.classList.toggle("visible", open);
        toggle.setAttribute("aria-expanded", open ? "true" : "false");
      } else setCollapsed(!app.classList.contains("forge-sidebar-collapsed"));
    });
    backdrop.addEventListener("click", closeMobileNav);
    $$(".nav [data-page]", sidebar).forEach(function (button) {
      button.title = button.textContent.trim();
      button.addEventListener("click", closeMobileNav);
    });

    var commands = [
      { title:"Workspace overview", detail:"See datasets, models, system status, and recent work", group:"Navigate", icon:"⌂", action:function(){ navigate("overview"); } },
      { title:"Prepare workspace", detail:"Add datasets and choose a base model", group:"Navigate", icon:"01", action:function(){ navigate("prepare"); } },
      { title:"Configure training", detail:"Choose method, data, and training settings", group:"Navigate", icon:"02", key:"T", action:function(){ navigate("train"); } },
      { title:"Run a model", detail:"Open local or connected model chat", group:"Navigate", icon:"03", key:"R", action:function(){ navigate("run"); } },
      { title:"Evaluate benchmarks", detail:"Run model evaluations and compare results", group:"Navigate", icon:"04", action:function(){ navigate("evaluate"); } },
      { title:"Export a model", detail:"Choose MLX, GGUF, Hub, or ternary export", group:"Navigate", icon:"05", action:function(){ navigate("export"); } },
      { title:"Model Manager", detail:"Browse downloaded models, inspect storage, pin, delete, and download checkpoints", group:"Navigate", icon:"M", action:function(){ navigate("compute"); } },
      { title:"Neural Playground", detail:"Inspect a model architecture, analyze weight similarity, and save a modified checkpoint", group:"Navigate", icon:"N", action:function(){ navigate("neural-playground"); } },
      { title:"Choose base model", detail:"Focus the model ID or local path field", group:"Actions", icon:"M", action:function(){ navigate("prepare"); var input=$("#baseModel"); if(input) input.focus(); } }
    ];

    var overlay = document.createElement("div");
    overlay.className = "forge-command-overlay";
    overlay.id = "forgeCommandOverlay";
    overlay.hidden = true;
    var panel = document.createElement("section");
    panel.className = "forge-command-panel";
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-modal", "true");
    panel.setAttribute("aria-label", "Quick open");
    var search = document.createElement("div");
    search.className = "forge-command-search";
    search.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.8" cy="10.8" r="6.3"/><path d="m16 16 4 4"/></svg>';
    var query = document.createElement("input");
    query.type = "text";
    query.id = "forgeCommandQuery";
    query.placeholder = "Search pages and actions…";
    query.setAttribute("autocomplete", "off");
    query.setAttribute("aria-label", "Search Forge");
    var shortcut = document.createElement("kbd");
    shortcut.textContent = "ESC";
    search.append(query, shortcut);
    var results = document.createElement("div");
    results.className = "forge-command-results";
    results.id = "forgeCommandResults";
    results.setAttribute("role", "listbox");
    var footer = document.createElement("div");
    footer.className = "forge-command-footer";
    footer.innerHTML = '<span><kbd>↑</kbd> <kbd>↓</kbd> Navigate</span><span><kbd>↵</kbd> Open</span><span><kbd>Esc</kbd> Close</span>';
    panel.append(search, results, footer);
    overlay.appendChild(panel);
    document.body.appendChild(overlay);

    var visibleCommands = [];
    var activeIndex = 0;
    function navigate(name) {
      closeMobileNav();
      var navButton = $('.nav [data-page="' + name + '"]');
      if (navButton) navButton.click();
      else if (typeof window.go === "function") window.go(name);
      updatePageLabel();
    }
    function updatePageLabel() {
      var active = $(".page.active");
      if (!active || !pageLabel) return;
      var heading = $("h1", active);
      pageLabel.textContent = "· " + (heading ? heading.textContent.trim() : active.id.replace("page-",""));
    }
    function closePalette() {
      overlay.hidden = true;
      query.value = "";
      activeIndex = 0;
      if (document.activeElement === query) quick.focus();
    }
    function choose(index) {
      var item = visibleCommands[index];
      if (!item) return;
      closePalette();
      item.action();
    }
    function renderResults() {
      var term = query.value.trim().toLowerCase();
      visibleCommands = commands.filter(function (item) {
        return !term || (item.title + " " + item.detail + " " + item.group).toLowerCase().indexOf(term) !== -1;
      });
      activeIndex = Math.min(activeIndex, Math.max(0, visibleCommands.length - 1));
      results.replaceChildren();
      if (!visibleCommands.length) {
        var empty = document.createElement("div");
        empty.className = "forge-command-empty";
        empty.textContent = "No matching pages or actions.";
        results.appendChild(empty);
        return;
      }
      var currentGroup = "";
      visibleCommands.forEach(function (item, index) {
        if (item.group !== currentGroup) {
          currentGroup = item.group;
          var group = document.createElement("div");
          group.className = "forge-command-group";
          group.textContent = currentGroup;
          results.appendChild(group);
        }
        var button = document.createElement("button");
        button.type = "button";
        button.className = "forge-command-item";
        button.setAttribute("role", "option");
        button.setAttribute("aria-selected", index === activeIndex ? "true" : "false");
        var icon = document.createElement("span");
        icon.className = "forge-command-icon";
        icon.textContent = item.icon;
        var copy = document.createElement("span");
        copy.className = "forge-command-copy";
        var name = document.createElement("strong");
        name.textContent = item.title;
        var detail = document.createElement("small");
        detail.textContent = item.detail;
        copy.append(name, detail);
        button.append(icon, copy);
        if (item.key) {
          var key = document.createElement("span");
          key.className = "forge-command-key";
          key.textContent = item.key;
          button.appendChild(key);
        }
        button.addEventListener("click", function () { choose(index); });
        button.addEventListener("mousemove", function () {
          activeIndex = index;
          $$(".forge-command-item", results).forEach(function (node, i) {
            node.setAttribute("aria-selected", i === activeIndex ? "true" : "false");
          });
        });
        results.appendChild(button);
      });
    }
    function openPalette() {
      closeMobileNav();
      overlay.hidden = false;
      renderResults();
      query.focus();
    }
    quick.addEventListener("click", openPalette);
    overlay.addEventListener("mousedown", function (event) {
      if (event.target === overlay) closePalette();
    });
    query.addEventListener("input", function () { activeIndex = 0; renderResults(); });
    query.addEventListener("keydown", function (event) {
      if (event.key === "ArrowDown") { event.preventDefault(); activeIndex = Math.min(visibleCommands.length - 1, activeIndex + 1); renderResults(); }
      else if (event.key === "ArrowUp") { event.preventDefault(); activeIndex = Math.max(0, activeIndex - 1); renderResults(); }
      else if (event.key === "Enter") { event.preventDefault(); choose(activeIndex); }
      else if (event.key === "Escape") { event.preventDefault(); closePalette(); }
    });
    document.addEventListener("keydown", function (event) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        if (overlay.hidden) openPalette(); else closePalette();
      } else if (event.key === "Escape") {
        if (!overlay.hidden) closePalette();
        else if (isMobile() && sidebar.classList.contains("open")) closeMobileNav();
      }
    });

    function wireDatasetDrop() {
      var drop = $(".dataset-drop"), input = $("#upload");
      if (!drop || !input) return;
      var strong = $("strong", drop);
      if (strong) strong.textContent = "Drop files here";
      drop.title = "Drop supported dataset files here, or click to browse";
      ["dragenter", "dragover"].forEach(function (type) {
        drop.addEventListener(type, function (event) {
          event.preventDefault();
          event.stopPropagation();
          drop.classList.add("drag-over");
        });
      });
      ["dragleave", "dragend"].forEach(function (type) {
        drop.addEventListener(type, function (event) {
          event.preventDefault();
          if (!event.relatedTarget || !drop.contains(event.relatedTarget)) drop.classList.remove("drag-over");
        });
      });
      drop.addEventListener("drop", function (event) {
        event.preventDefault();
        event.stopPropagation();
        drop.classList.remove("drag-over");
        var files = event.dataTransfer && event.dataTransfer.files;
        if (!files || !files.length) return;
        try {
          var transfer = new DataTransfer();
          Array.prototype.forEach.call(files, function (file) { transfer.items.add(file); });
          input.files = transfer.files;
          input.dispatchEvent(new Event("change", { bubbles:true }));
        } catch (_) {
          if (window.toast) window.toast("This browser could not accept dropped files. Use the dataset browse control instead.", "warning");
        }
      });
    }
    wireDatasetDrop();

    var main = $("main");
    if (main) {
      var observer = new MutationObserver(updatePageLabel);
      $$(".page", main).forEach(function (page) {
        observer.observe(page, { attributes:true, attributeFilter:["class"] });
      });
    }
    window.addEventListener("resize", function () { if (!isMobile()) closeMobileNav(); });
    updatePageLabel();
    toggle.title = app.classList.contains("forge-sidebar-collapsed") ? "Expand navigation" : "Collapse navigation";
    toggle.setAttribute("aria-expanded", app.classList.contains("forge-sidebar-collapsed") ? "false" : "true");
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();

/* Forge Cobalt workspace refresh: clear hierarchy, compact navigation, and one restrained design system. */
(function () {
  "use strict";
  if (window.__forgeCobaltRefresh) return;
  window.__forgeCobaltRefresh = true;

  var style = document.createElement("style");
  style.id = "forge-cobalt-design-system";
  style.textContent = `
    :root {
      --forge-canvas:#f5f7fb; --forge-surface:#fff; --forge-soft:#f7f8fc;
      --forge-ink:#182235; --forge-muted:#7a8497; --forge-line:#e8edf4;
      --forge-blue:#315ee8; --forge-blue-deep:#244bc2; --forge-blue-soft:#edf2ff;
      --forge-green:#397653; --forge-red:#b84a42;
      --forge-shadow:0 2px 12px rgba(27,43,75,.045);
      --bg:var(--forge-canvas); --paper:var(--forge-surface); --ink:var(--forge-ink);
      --muted:var(--forge-muted); --line:var(--forge-line); --soft:var(--forge-soft);
      --accent:var(--forge-blue);
    }
    html,body { background:var(--forge-canvas) !important; color:var(--forge-ink) !important; }
    button,input,select,textarea { font-family:inherit; }
    .app { grid-template-columns:208px minmax(0,1fr) !important; grid-template-rows:48px minmax(0,1fr) !important; }
    .titlebar {
      height:48px !important; padding:0 18px !important; gap:12px !important;
      background:#fff !important; border:0 !important; box-shadow:0 1px 0 var(--forge-line);
      backdrop-filter:none !important; -webkit-backdrop-filter:none !important;
    }
    .titlebar .title {
      flex:0 0 auto !important; margin:0 2px 0 3px !important; text-align:left !important;
      color:var(--forge-ink) !important; font-size:13px !important; font-weight:750 !important;
      letter-spacing:-.045em !important;
    }
    .forge-page-label { color:#8994a7 !important; font-size:11px !important; }
    .forge-shell-btn {
      height:30px !important; min-width:30px !important; padding:0 9px !important;
      border:0 !important; border-radius:8px !important; color:#69758b !important;
      background:transparent !important; font-size:10px !important;
    }
    .forge-shell-btn:hover { border:0 !important; background:#f1f4fa !important; color:var(--forge-ink) !important; }
    .forge-quick-open { margin-left:8px !important; background:#f5f7fb !important; border:0 !important; }
    .forge-quick-open kbd { border:0 !important; border-radius:4px !important; background:#e9edf5 !important; color:#778299 !important; padding:2px 5px !important; }
    .update-control { gap:5px !important; max-width:initial !important; margin-left:auto !important; }
    .update-status { display:none !important; }
    .update-status.available,.update-status.error { display:inline-block !important; max-width:150px !important; font-size:10px !important; }
    #checkUpdate {
      width:30px !important; height:30px !important; padding:0 !important; border:0 !important;
      border-radius:8px !important; background:#f5f7fb !important; color:#68758b !important; font-size:16px !important;
    }
    #checkUpdate:hover { background:var(--forge-blue-soft) !important; color:var(--forge-blue) !important; }
    #applyUpdate { border:0 !important; border-radius:8px !important; background:var(--forge-blue) !important; color:#fff !important; }
    .notification-menu { margin-left:2px; }
    #notifBtn {
      width:32px !important; height:32px !important; min-width:32px !important; padding:0 !important;
      display:inline-flex !important; align-items:center !important; justify-content:center !important;
      gap:0 !important; border:0 !important; border-radius:9px !important;
      background:#f5f7fb !important; color:#69758a !important; font-size:0 !important; position:relative;
    }
    #notifBtn:hover { background:var(--forge-blue-soft) !important; color:var(--forge-blue) !important; }
    #notifBtn svg { width:16px; height:16px; stroke:currentColor; fill:none; stroke-width:1.7; }
    #notifBadge { position:absolute; right:5px; top:5px; margin:0 !important; }
    .sidebar {
      top:48px !important; height:calc(100vh - 48px) !important; overflow-y:auto !important;
      padding:18px 12px 12px !important; background:#fff !important; border:0 !important;
      box-shadow:1px 0 0 var(--forge-line);
    }
    .brand { padding:2px 9px 19px !important; gap:10px !important; }
    .brand .mark { width:28px !important; height:26px !important; }
    .brand-name { color:var(--forge-ink) !important; font-size:15px !important; font-weight:750 !important; }
    .brand-by { color:#98a2b3 !important; font-size:9px !important; }
    .sidebar > .nav-label { display:none !important; }
    .nav { display:flex !important; flex-direction:column !important; gap:0 !important; }
    .forge-nav-section { display:grid; gap:3px; }
    .forge-nav-section + .forge-nav-section { margin-top:15px; }
    .forge-nav-heading {
      padding:0 10px 6px !important; color:#9aa4b5 !important; font-size:8px !important;
      line-height:1.2; font-weight:750 !important; letter-spacing:.13em !important; text-transform:uppercase;
    }
    .nav .forge-nav-link {
      width:100%; min-height:34px !important; padding:7px 10px 7px 12px !important;
      display:flex !important; align-items:center !important; gap:10px !important;
      position:relative; border:0 !important; border-radius:8px !important;
      background:transparent !important; color:#69758a !important; text-align:left;
      font-size:11px !important; font-weight:550 !important; transition:background .15s,color .15s;
    }
    .nav .forge-nav-link:hover { background:#f5f7fb !important; color:var(--forge-ink) !important; }
    .nav .forge-nav-link.active { background:var(--forge-blue-soft) !important; color:var(--forge-blue-deep) !important; font-weight:700 !important; }
    .nav .forge-nav-link.active::before {
      content:""; position:absolute; left:0; top:7px; bottom:7px; width:3px;
      border-radius:0 3px 3px 0; background:var(--forge-blue);
    }
    .nav .forge-nav-link svg { width:15px !important; height:15px !important; flex:none; }
    .nav .forge-nav-link .number,.nav .forge-nav-link .nav-number {
      margin-left:auto !important; color:#99a4b5 !important; font:9px ui-monospace,monospace !important;
    }
    .nav .forge-nav-link.active .number { color:var(--forge-blue) !important; }
    .forge-nav-more-wrap { margin-top:14px; }
    .forge-nav-more {
      width:100%; min-height:34px; display:flex; align-items:center; gap:9px;
      padding:7px 10px 7px 12px; border:0; border-radius:8px; background:transparent;
      color:#7a8599; text-align:left; font-size:10px; font-weight:650; cursor:pointer;
    }
    .forge-nav-more:hover { background:#f5f7fb; color:var(--forge-ink); }
    .forge-nav-more svg { width:14px; height:14px; stroke:currentColor; fill:none; stroke-width:1.8; transition:transform .18s; }
    .forge-nav-more[aria-expanded="true"] svg { transform:rotate(90deg); }
    .forge-nav-more-count { margin-left:auto; color:#a0aabd; font:9px ui-monospace,monospace; }
    .forge-nav-overflow { display:grid; gap:3px; padding:5px 0 0 7px; }
    .forge-nav-overflow[hidden] { display:none !important; }
    .forge-nav-overflow .forge-nav-link { min-height:31px !important; font-size:10px !important; }
    .sidebar .grow { flex:1; min-height:18px; }
    .profile { padding:12px 6px 4px !important; border-top:1px solid #f0f2f6 !important; gap:9px !important; }
    .avatar { width:29px !important; height:29px !important; background:#e9efff !important; color:#3557b2 !important; font-size:9px !important; }
    .person { color:#38445a !important; font-size:10px !important; }
    .person small { color:#9aa4b4 !important; font-size:9px !important; }
    main { max-width:1540px !important; padding:31px clamp(20px,3.8vw,54px) 54px !important; }
    .page-head { align-items:flex-end !important; margin-bottom:21px !important; gap:18px !important; }
    .eyebrow,.fl-eyebrow {
      margin-bottom:8px !important; color:var(--forge-blue) !important; font-size:8px !important;
      font-weight:800 !important; letter-spacing:.14em !important; text-transform:uppercase;
    }
    .page h1,.fl-page-head h1 {
      color:var(--forge-ink) !important; font-size:31px !important; font-weight:720 !important;
      letter-spacing:-.065em !important; line-height:1.08 !important;
    }
    .sub,.fl-sub { max-width:78ch; margin-top:7px !important; color:#8792a5 !important; font-size:11px !important; line-height:1.55 !important; }
    .grid { gap:14px !important; }
    .card,.fl-card,.fa-card,.forge-overview-card {
      min-width:0; border:0 !important; border-radius:13px !important;
      background:#fff !important; box-shadow:var(--forge-shadow) !important; overflow:hidden;
    }
    .card-head,.fl-card-head,.fa-head,.forge-overview-card-head { padding:15px 17px !important; border:0 !important; }
    .card-title,.form-title,.fl-card-head strong,.fa-head strong,.forge-overview-card-head strong {
      color:#2c3850 !important; font-size:11px !important; font-weight:720 !important;
    }
    .card-sub,.form-copy,.fl-card-head small,.fa-head small,.forge-overview-card-head span { color:#929db0 !important; font-size:9px !important; }
    .line { background:#f0f3f8 !important; }
    .form-card,.monitor { padding:17px !important; border:0 !important; }
    .field { margin-bottom:12px !important; }
    .field label,.fl-field label,.fa-field label { color:#758198 !important; font-size:9px !important; font-weight:650 !important; }
    .hint { color:#a0aabc !important; }
    .input,.select,.fl-input,.fl-select,.fl-textarea,.fa-input,.fa-select,.fa-textarea,
    input:not([type="checkbox"]):not([type="radio"]):not([type="file"]),select,textarea {
      border:1px solid #e5eaf2 !important; border-radius:8px !important;
      background:#fff !important; color:#344158 !important; box-shadow:none !important;
    }
    .input,.select { height:36px !important; padding:0 10px !important; font-size:10px !important; }
    textarea { line-height:1.55; }
    .input:focus,.select:focus,textarea:focus,.fl-input:focus,.fl-select:focus,.fl-textarea:focus,
    .fa-input:focus,.fa-select:focus,.fa-textarea:focus {
      outline:0 !important; border-color:#9eb4f7 !important; box-shadow:0 0 0 3px rgba(49,94,232,.09) !important;
    }
    input[type="checkbox"],input[type="radio"] { accent-color:var(--forge-blue); }
    .btn,.fl-btn,.fa-btn,.update-btn {
      min-height:32px; padding:7px 11px !important; border:0 !important;
      border-radius:8px !important; background:#f1f4f9 !important; color:#596780 !important;
      font-size:10px !important; font-weight:680 !important; box-shadow:none !important;
    }
    .btn:hover,.fl-btn:hover,.fa-btn:hover,.update-btn:hover { border:0 !important; background:#e9eef8 !important; color:#33415b !important; }
    .btn.dark,.send,.fl-btn.primary,.fa-btn.primary,#goTrain {
      border:0 !important; background:var(--forge-blue) !important; color:#fff !important;
      box-shadow:0 2px 5px rgba(49,94,232,.12) !important;
    }
    .btn.dark:hover,.send:hover,.fl-btn.primary:hover,.fa-btn.primary:hover,#goTrain:hover { background:var(--forge-blue-deep) !important; }
    .tag { border:0 !important; border-radius:6px !important; background:#f0f3f8 !important; color:#78849a !important; }
    .tag.green { background:#edf6ef !important; color:var(--forge-green) !important; }
    .tag.red { background:#fbeeed !important; color:var(--forge-red) !important; }
    .status-card { background:#edf3ff !important; border:0 !important; border-radius:11px !important; padding:12px 15px !important; }
    .status-title { color:#344c83 !important; }
    .status-detail { color:#7588b3 !important; }
    .steps { gap:7px !important; margin:0 0 18px !important; }
    .step { border:0 !important; border-radius:7px !important; background:transparent !important; padding:5px 7px !important; color:#a0aabd !important; }
    .step:not(:last-child):after { display:block !important; background:#e4e9f2 !important; margin:0 7px !important; }
    .step b { width:19px !important; height:19px !important; border:0 !important; background:#e9edf5 !important; color:#8190a8 !important; }
    .step.active { color:var(--forge-blue-deep) !important; }
    .step.active b { background:var(--forge-blue) !important; color:#fff !important; }
    .step.completed { color:#54815e !important; }
    .step.completed b { background:#e6f2e8 !important; color:#54815e !important; }
    .dataset-drop {
      min-height:78px !important; margin:10px 17px 14px !important; padding:14px !important;
      border:1px dashed #cbd7f2 !important; border-radius:10px !important;
      background:#f8faff !important; color:#8997b0 !important;
    }
    .dataset-drop:hover,.dataset-drop.drag-over { background:#eff4ff !important; border-color:#8da7ed !important; color:var(--forge-blue) !important; }
    .dataset-drop strong { color:#405b9a !important; font-size:10px !important; }
    .dataset-drop span { color:#91a0bf !important; font-size:9px !important; }
    .dataset-ingest { margin:10px 17px 14px !important; border:1px dashed #cbd7f2 !important; border-radius:10px !important; background:#f8faff !important; overflow:hidden; }
    .dataset-ingest .dataset-drop {
      min-height:64px !important; margin:0 !important; padding:12px 14px !important;
      width:100%; display:flex !important; flex-direction:row !important; align-items:center !important;
      justify-content:space-between !important; gap:12px !important; border:0 !important;
      border-radius:0 !important; background:transparent !important; text-align:left !important;
    }
    .dataset-drop-copy { display:grid; gap:3px; min-width:0; }
    .dataset-ingest .dataset-drop-copy strong { color:#405b9a !important; font-size:10px !important; }
    .dataset-ingest .dataset-drop-copy span { color:#91a0bf !important; font-size:9px !important; }
    .dataset-browse-label { margin-left:auto; flex:none; color:#315ee8; font-size:9px; font-weight:700; }
    .dataset-ingest .dataset-upload-progress { display:grid; gap:0; padding:0 14px !important; }
    .dataset-ingest .dataset-upload-item { border:0; border-top:1px solid #e3eaff; border-radius:0; background:transparent; padding:10px 0 1px; }
    .dataset-ingest .dataset-upload-track { height:4px; margin:7px 0 6px; }
    .dataset-ingest .dataset-upload-fill.processing { background:#315ee8; animation:none; }
    .dataset-list { padding:0 17px 16px !important; gap:6px !important; }
    .dataset-row,.run-row,.eval-history-row,.fl-row { border:0 !important; border-radius:8px !important; background:#f7f8fb !important; }
    .dataset-row:hover,.run-row:hover,.run-row.selected,.eval-history-row:hover,.eval-history-row.selected,.fl-row.selected {
      border:0 !important; background:#eef3ff !important;
    }
    .file-icon { border:0 !important; background:#eaf0ff !important; color:#5472c3 !important; }
    .dataset-name,.run-name,.eval-history-copy strong { color:#3b4962 !important; }
    .dataset-meta,.run-meta,.eval-history-copy span { color:#96a1b3 !important; }
    .metric,.forge-overview-stat,.fl-stat,.fa-metric {
      border:0 !important; border-radius:11px !important; background:#fff !important; box-shadow:var(--forge-shadow) !important;
    }
    .metric-label,.forge-overview-stat small,.fl-stat small,.fa-metric small { color:#8995aa !important; }
    .metric-value,.forge-overview-stat strong,.fl-stat strong,.fa-metric strong { color:#26344e !important; }
    .metric-foot,.forge-overview-stat span,.fl-stat span { color:#9aa5b7 !important; }
    .meter,.monitor-gauge { background:#edf1f7 !important; }
    .meter i { background:var(--forge-blue) !important; }
    .monitor-gauge i { background:#4e8a68 !important; }
    .monitor-box { border-top:1px solid #f0f3f7 !important; }
    .monitor-box small { color:#929db0 !important; }
    .monitor-box b { color:#34415a !important; }
    .log { color:#68758d !important; }
    .log-row time { color:#a3adbd !important; }
    .chat-side { background:#f7f8fc !important; border:0 !important; }
    .chat-top { border-bottom:1px solid #f0f2f7 !important; }
    .chat-model { color:#3a4862 !important; }
    .chat-body { background:#fff !important; }
    .welcome h2 { color:#24324b !important; font-size:20px !important; }
    .welcome p { color:#96a1b4 !important; }
    .bubble { border-radius:11px !important; background:#f1f4f9 !important; color:#34415a !important; }
    .message.user .bubble { background:var(--forge-blue) !important; color:#fff !important; }
    .thinking { border:0 !important; border-radius:9px !important; background:#f6f8fc !important; }
    .thinking summary { color:#65728a !important; }
    .thinking-body { color:#66738c !important; }
    .composer { border:1px solid #e5eaf2 !important; border-radius:12px !important; box-shadow:0 3px 14px rgba(27,43,75,.055) !important; }
    .composer textarea { border:0 !important; box-shadow:none !important; }
    .compose-row select { border:0 !important; background:#f4f6fa !important; }
    .send { width:31px !important; height:31px !important; border-radius:8px !important; }
    .chat-note { color:#a4adbd !important; }
    .benchmark-option,.format { border:0 !important; border-radius:10px !important; background:#f7f8fb !important; }
    .benchmark-option:hover,.format:hover { border:0 !important; background:#eef3ff !important; }
    .benchmark-option.selected,.format.active { border:0 !important; background:#edf2ff !important; box-shadow:inset 0 0 0 1px #dbe5ff !important; }
    .benchmark-option strong { color:#384761 !important; }
    .benchmark-option span,.benchmark-option small { color:#8995aa !important; }
    .eval-suite-result,.fa-row { border-color:#f0f2f6 !important; }
    .eval-suite-result strong { color:#3b4962 !important; }
    .eval-suite-result b { color:var(--forge-green) !important; }
    .fl-pill { border:0 !important; border-radius:5px !important; }
    .fl-empty,.fa-empty { border:1px dashed #dfe5ef !important; border-radius:9px !important; background:#fafbfe !important; }
    .fl-result,.fa-result,.fa-answer { border:0 !important; border-radius:9px !important; background:#f5f7fb !important; }
    .fa-table th,.fa-table td { border-color:#eff2f7 !important; }
    .modal-back { background:rgba(19,29,48,.42) !important; backdrop-filter:none !important; }
    .modal { border:0 !important; border-radius:14px !important; box-shadow:0 18px 55px rgba(18,30,54,.18) !important; }
    .modal h2 { color:#25324b !important; }
    .note { border:0 !important; background:#f5f7fb !important; border-radius:8px !important; }
    .forge-command-overlay { background:rgba(17,27,46,.42) !important; backdrop-filter:none !important; }
    .forge-command-panel { border:0 !important; border-radius:14px !important; box-shadow:0 20px 65px rgba(12,22,42,.2) !important; }
    .forge-command-search,.forge-command-footer { border-color:#eff2f7 !important; }
    .forge-command-item:hover,.forge-command-item[aria-selected="true"] { background:#edf2ff !important; }
    .forge-command-icon { border:0 !important; background:#eff3ff !important; color:var(--forge-blue) !important; }
    .forge-sidebar-backdrop { background:rgba(18,28,47,.35) !important; }
    .toast { border-radius:9px !important; background:#1b2943 !important; }
    .error-text { color:var(--forge-red) !important; }
    .page-run.active { height:calc(100vh - 120px) !important; }
    .run-main { height:calc(100vh - 48px) !important; }
    :focus-visible { outline:2px solid rgba(49,94,232,.72) !important; outline-offset:2px; }
    @media(max-width:900px) {
      .app { grid-template-columns:208px minmax(0,1fr) !important; }
      main { padding:26px 20px 40px !important; }
    }
    @media(max-width:640px) {
      .app { grid-template-columns:minmax(0,1fr) !important; grid-template-rows:48px minmax(0,1fr) !important; }
      .titlebar { padding:0 9px !important; gap:6px !important; }
      .titlebar .title { display:block !important; font-size:12px !important; }
      .forge-page-label { display:none !important; }
      .update-control { max-width:calc(100% - 102px) !important; }
      .update-status.available,.update-status.error { display:none !important; }
      .update-btn { min-height:29px !important; }
      .sidebar { top:48px !important; height:calc(100vh - 48px) !important; }
      main { padding:22px 14px 34px !important; }
      .page-head { flex-direction:column; align-items:flex-start !important; }
      .page h1,.fl-page-head h1 { font-size:27px !important; }
      .metric-grid { grid-template-columns:repeat(2,minmax(0,1fr)) !important; }
      .steps { overflow-x:auto; padding-bottom:3px; }
      .step { flex:none; }
      .chat-card { grid-template-columns:1fr !important; }
      .chat-side { display:none !important; }
      .page-run.active { height:calc(100vh - 92px) !important; }
      .run-main { padding:18px 12px !important; }
      .forge-overview-grid,.fl-stat-grid { grid-template-columns:repeat(2,minmax(0,1fr)) !important; }
      .forge-overview-columns { grid-template-columns:1fr !important; }
    }
    @media(prefers-reduced-motion:reduce) {
      *,*::before,*::after { scroll-behavior:auto !important; animation-duration:.01ms !important; animation-iteration-count:1 !important; transition-duration:.01ms !important; }
    }
  `;
  document.head.appendChild(style);

  function makeSection(label, pages, byId) {
    var section = document.createElement("section");
    section.className = "forge-nav-section";
    var heading = document.createElement("div");
    heading.className = "forge-nav-heading";
    heading.textContent = label;
    section.appendChild(heading);
    pages.forEach(function (name) {
      var button = byId[name];
      if (!button) return;
      button.classList.add("forge-nav-link");
      section.appendChild(button);
    });
    return section;
  }

  function relabel(button, label) {
    if (!button || !label) return;
    var hasIcon = Boolean(button.querySelector("svg"));
    if (hasIcon) {
      for (var i = 0; i < button.childNodes.length; i++) {
        if (button.childNodes[i].nodeType === 3 && button.childNodes[i].nodeValue.trim()) {
          button.childNodes[i].nodeValue = " " + label;
          return;
        }
      }
    }
    var spans = button.querySelectorAll("span");
    if (spans.length) spans[spans.length - 1].textContent = label;
  }

  function initialize() {
    var nav = document.querySelector(".sidebar .nav");
    if (!nav || nav.dataset.forgeCobaltReady === "1") return;
    var buttons = Array.prototype.slice.call(nav.querySelectorAll("[data-page]"));
    var byId = {};
    buttons.forEach(function (button) { byId[button.dataset.page] = button; });
    if (!Object.keys(byId).length) return;

    relabel(byId.run, "Chat");
    relabel(byId.models, "Model catalog");
    relabel(byId["data-lab"], "Data lab");
    relabel(byId.playground, "Playground");
    relabel(byId.system, "System");
    relabel(byId.vision, "Vision");

    nav.replaceChildren();
    nav.appendChild(makeSection("Workspace", ["overview","prepare","train","run","evaluate"], byId));
    nav.appendChild(makeSection("Library", ["compute","export"], byId));

    var extras = ["vision","models","data-lab","experiments","playground","system","neural-playground"].filter(function (name) { return Boolean(byId[name]); });
    var moreWrap = document.createElement("div");
    moreWrap.className = "forge-nav-more-wrap";
    var moreButton = document.createElement("button");
    moreButton.type = "button";
    moreButton.className = "forge-nav-more";
    moreButton.setAttribute("aria-expanded", "false");
    moreButton.setAttribute("aria-controls", "forgeNavOverflow");
    moreButton.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m9 18 6-6-6-6"/></svg><span>More tools</span><span class="forge-nav-more-count">' + extras.length + '</span>';
    var moreContent = document.createElement("div");
    moreContent.className = "forge-nav-overflow";
    moreContent.id = "forgeNavOverflow";
    moreContent.hidden = true;
    extras.forEach(function (name) {
      if (!byId[name]) return;
      byId[name].classList.add("forge-nav-link");
      moreContent.appendChild(byId[name]);
    });
    moreWrap.append(moreButton, moreContent);
    nav.appendChild(moreWrap);

    var known = ["overview","prepare","train","run","evaluate","compute","export"].concat(extras);
    var remaining = Object.keys(byId).filter(function (name) { return known.indexOf(name) === -1; });
    if (remaining.length) nav.appendChild(makeSection("Other", remaining, byId));

    function setMore(open) {
      moreContent.hidden = !open;
      moreButton.setAttribute("aria-expanded", open ? "true" : "false");
    }
    moreButton.addEventListener("click", function () { setMore(moreContent.hidden); });
    extras.forEach(function (name) {
      byId[name].addEventListener("click", function () { setMore(true); });
    });

    var pages = document.querySelectorAll("main .page");
    if (typeof MutationObserver !== "undefined") {
      var observer = new MutationObserver(function () {
        Array.prototype.forEach.call(document.querySelectorAll("main .page"), function (page) {
          if (page.classList.contains("active") && extras.indexOf(page.id.replace(/^page-/,"")) !== -1) setMore(true);
        });
      });
      Array.prototype.forEach.call(pages, function (page) {
        observer.observe(page, { attributes:true, attributeFilter:["class"] });
      });
    }
    Array.prototype.forEach.call(pages, function (page) {
      if (page.classList.contains("active") && extras.indexOf(page.id.replace(/^page-/,"")) !== -1) setMore(true);
    });
    nav.dataset.forgeCobaltReady = "1";
    nav.setAttribute("aria-label", "Forge navigation");
  }

  function compactHeader() {
    var check = document.getElementById("checkUpdate");
    if (check) {
      check.textContent = "↻";
      check.setAttribute("aria-label", "Check for updates");
      check.title = "Check for updates";
    }
    var notifications = document.getElementById("notifBtn");
    if (notifications && !notifications.querySelector("svg")) {
      var icon = document.createElementNS("http://www.w3.org/2000/svg","svg");
      icon.setAttribute("viewBox","0 0 24 24");
      icon.setAttribute("aria-hidden","true");
      icon.innerHTML = '<path d="M18 9a6 6 0 0 0-12 0c0 7-3 7-3 9h18c0-2-3-2-3-9"/><path d="M10 21h4"/>';
      notifications.insertBefore(icon, notifications.firstChild);
      Array.prototype.forEach.call(notifications.childNodes,function(node){ if(node.nodeType===3) node.nodeValue=""; });
      notifications.setAttribute("aria-label","Open notification history");
      notifications.title="Notifications";
    }
  }

  function boot() { compactHeader(); initialize(); }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () { window.setTimeout(boot,0); }, { once:true });
  } else window.setTimeout(boot,0);
})();

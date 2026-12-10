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
      { title:"Add training data", detail:"Choose one or more local dataset files", group:"Actions", icon:"+", key:"U", action:function(){ var input=$("#upload"); if(input) input.click(); } },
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
      if (strong) strong.textContent = "Drop dataset files here or browse";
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
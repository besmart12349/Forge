/* Forge workspace UI: restrained neutral design system, clean sidebar, structured training flow, and quick navigation. */
(function () {
  "use strict";
  if (window.__forgeWorkspaceRefresh) return;
  window.__forgeWorkspaceRefresh = true;

  var $ = function (selector, root) { return (root || document).querySelector(selector); };
  var $$ = function (selector, root) { return Array.prototype.slice.call((root || document).querySelectorAll(selector)); };
  var style = document.createElement("style");
  style.id = "forge-workspace-refresh-css";
  style.textContent = `
    :root {
      --bg: #f8f8f7;
      --paper: #ffffff;
      --soft: #f3f3f1;
      --line: #e5e5e2;
      --line-strong: #d4d4cf;
      --ink: #171717;
      --ink-secondary: #525252;
      --muted: #737373;
      --accent: #171717;
      --accent-hover: #2e2e2e;
      --green: #15803d;
      --green-bg: #f0fdf4;
      --red: #b91c1c;
      --red-bg: #fef2f2;
      --amber: #a16207;
      --amber-bg: #fefce8;
      --blue: #1d4ed8;
      --blue-bg: #eff6ff;
      --shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
      --shadow-md: 0 8px 24px rgba(0, 0, 0, 0.08);
      --radius-sm: 6px;
      --radius-md: 8px;
      --radius-lg: 10px;
    }

    html { scroll-behavior: smooth; }
    body {
      background: var(--bg) !important;
      color: var(--ink);
      font: 13px/1.5 -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", sans-serif;
      letter-spacing: -0.01em;
      -webkit-font-smoothing: antialiased;
    }

    /* Shell & Titlebar */
    .app { grid-template-columns: 232px minmax(0, 1fr); grid-template-rows: 44px 1fr; }
    .titlebar {
      height: 44px;
      gap: 8px;
      padding: 0 16px;
      background: #ffffff !important;
      border-bottom: 1px solid var(--line);
      backdrop-filter: none !important;
    }
    .titlebar:after { display: none !important; content: none !important; }
    .titlebar .title {
      text-align: left;
      flex: 0 0 auto;
      margin: 0 2px;
      color: var(--ink);
      font-size: 13px;
      font-weight: 600;
      letter-spacing: -0.02em;
    }
    .forge-page-label {
      color: var(--muted);
      font-size: 13px;
      font-weight: 400;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .forge-shell-btn {
      height: 30px;
      min-width: 30px;
      padding: 0 8px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      border: 1px solid transparent;
      border-radius: var(--radius-sm);
      background: transparent;
      color: var(--ink-secondary);
      font-size: 12px;
      font-weight: 500;
      transition: background 0.12s ease, border-color 0.12s ease, color 0.12s ease;
    }
    .forge-shell-btn:hover {
      background: var(--soft);
      border-color: var(--line);
      color: var(--ink);
    }
    .forge-shell-btn svg { width: 15px; height: 15px; stroke: currentColor; fill: none; stroke-width: 1.75; }
    .forge-quick-open {
      border-color: var(--line);
      background: var(--bg);
      color: var(--muted);
      margin-left: 8px;
      padding: 0 10px;
    }
    .forge-quick-open:hover { background: #ffffff; color: var(--ink); }
    .forge-quick-open kbd {
      font: 10px ui-monospace, SFMono-Regular, Menlo, monospace;
      color: var(--muted);
      background: #ffffff;
      border: 1px solid var(--line);
      border-radius: 4px;
      padding: 1px 5px;
    }
    .update-status { font-size: 12px; color: var(--muted); }
    .update-btn {
      border: 1px solid var(--line);
      background: #ffffff;
      color: var(--ink);
      border-radius: var(--radius-sm);
      padding: 5px 10px;
      font-size: 12px;
      font-weight: 500;
    }
    .update-btn:hover:not(:disabled) { background: var(--soft); border-color: var(--line-strong); }
    .update-primary {
      background: var(--ink);
      border-color: var(--ink);
      color: #ffffff;
    }
    .update-primary:hover:not(:disabled) { background: var(--accent-hover); }

    /* Sidebar */
    .sidebar {
      top: 44px;
      height: calc(100vh - 44px);
      padding: 14px 10px;
      background: #fafaf9 !important;
      border-right: 1px solid var(--line);
    }
    .brand { padding: 4px 8px 16px; gap: 10px; }
    .brand-name { font-size: 14px; font-weight: 650; letter-spacing: -0.025em; color: var(--ink); }
    .brand-by { font-size: 11px; color: var(--muted); margin-top: 0; }
    .workspace {
      margin: 0 2px 14px;
      background: #ffffff;
      border: 1px solid var(--line);
      border-radius: var(--radius-md);
      padding: 8px 10px;
    }
    .ws-avatar { background: var(--ink); border-radius: 6px; font-size: 11px; }
    .ws-label { font-size: 10px; letter-spacing: 0.06em; color: var(--muted); }
    .ws-name { font-size: 12px; font-weight: 600; color: var(--ink); }
    .nav-label {
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      font-weight: 600;
      padding: 14px 10px 6px;
    }
    .nav { gap: 2px; }
    .nav button {
      min-height: 34px;
      padding: 7px 10px;
      border-radius: var(--radius-sm);
      font-size: 13px;
      font-weight: 450;
      color: var(--ink-secondary);
      box-shadow: none !important;
      transform: none !important;
      transition: background 0.12s ease, color 0.12s ease;
    }
    .nav button:hover { background: #efefec !important; color: var(--ink) !important; transform: none !important; }
    .nav button.active {
      background: #e9e9e5 !important;
      color: var(--ink) !important;
      font-weight: 600;
      box-shadow: none !important;
    }
    .nav button.active svg { color: var(--ink) !important; }
    .nav svg { width: 15px; height: 15px; stroke-width: 1.75; color: var(--muted); }
    .nav .number { font-size: 11px; color: var(--muted); }
    .profile { padding: 12px 6px 2px; border-top: 1px solid var(--line); }
    .avatar { background: #e7e5e4; color: #44403c; font-size: 11px; }
    .person { font-size: 12px; font-weight: 600; color: var(--ink); }
    .person small { font-size: 11px; color: var(--muted); }

    /* Main Content & Typography */
    main { max-width: 1360px; padding: 28px clamp(20px, 3.5vw, 44px) 52px; }
    .page-head { margin-bottom: 22px; gap: 16px; }
    .eyebrow {
      margin-bottom: 6px;
      font-size: 11px;
      letter-spacing: 0.06em;
      color: var(--muted);
      font-weight: 600;
    }
    .page h1 {
      font-size: 24px !important;
      font-weight: 650;
      letter-spacing: -0.03em;
      line-height: 1.2;
      color: var(--ink);
    }
    .sub {
      max-width: 68ch;
      font-size: 13px;
      line-height: 1.5;
      color: var(--muted);
      margin-top: 6px;
    }

    /* Cards, Forms & Buttons */
    .grid { gap: 14px; }
    .card {
      background: var(--paper);
      border: 1px solid var(--line);
      border-radius: var(--radius-md);
      box-shadow: var(--shadow);
    }
    .card-head { padding: 14px 16px; }
    .form-card { padding: 18px; }
    .form-title, .card-title { font-size: 13px; font-weight: 650; color: var(--ink); }
    .form-copy, .card-sub { font-size: 12px; line-height: 1.45; color: var(--muted); margin-top: 3px; }
    .line { background: var(--line); }

    .field { margin-bottom: 12px; }
    .field label {
      margin-bottom: 5px;
      font-size: 12px;
      font-weight: 550;
      color: var(--ink-secondary);
    }
    .hint { font-size: 11px; color: var(--muted); }
    .input, .select {
      height: 36px;
      border: 1px solid var(--line);
      border-radius: var(--radius-sm);
      background: #ffffff;
      padding: 0 10px;
      font-size: 13px;
      color: var(--ink);
      transition: border-color 0.12s ease, box-shadow 0.12s ease;
    }
    .input:hover, .select:hover { border-color: var(--line-strong); }
    .input:focus, .select:focus, textarea:focus {
      border-color: var(--ink) !important;
      box-shadow: 0 0 0 2px rgba(23, 23, 23, 0.08) !important;
      outline: none;
    }
    textarea { border-radius: var(--radius-sm); font-size: 13px; }

    .btn {
      min-height: 34px;
      padding: 7px 12px;
      border: 1px solid var(--line);
      border-radius: var(--radius-sm);
      background: #ffffff;
      color: var(--ink);
      font-size: 12px;
      font-weight: 550;
      transition: background 0.12s ease, border-color 0.12s ease;
    }
    .btn:hover:not(:disabled) { background: var(--soft); border-color: var(--line-strong); }
    .btn.dark {
      background: var(--ink);
      border-color: var(--ink);
      color: #ffffff;
    }
    .btn.dark:hover:not(:disabled) { background: var(--accent-hover); border-color: var(--accent-hover); }

    .tag {
      padding: 3px 8px;
      border-radius: 999px;
      background: var(--soft);
      color: var(--ink-secondary);
      font-size: 11px;
      font-weight: 550;
    }
    .tag.green { background: var(--green-bg); color: var(--green); }
    .tag.red { background: var(--red-bg); color: var(--red); }

    /* Stepper */
    .steps { gap: 8px; margin: 0 0 20px; }
    .step {
      min-width: 0;
      gap: 8px;
      font-size: 12px;
      font-weight: 500;
      color: var(--muted);
      padding: 8px 10px;
      border: 1px solid var(--line);
      border-radius: var(--radius-md);
      background: #ffffff;
    }
    .step:not(:last-child):after { display: none; }
    .step:hover { border-color: var(--line-strong); color: var(--ink); }
    .step b {
      width: 20px;
      height: 20px;
      flex: none;
      font-size: 11px;
      border-color: var(--line);
      color: var(--muted);
    }
    .step.active {
      color: var(--ink);
      border-color: var(--ink);
      background: #ffffff;
      font-weight: 600;
    }
    .step.active b { background: var(--ink); border-color: var(--ink); color: #ffffff; }
    .step.completed { color: var(--ink-secondary); border-color: var(--line); background: var(--soft); }
    .step.completed b { background: var(--green-bg); color: var(--green); border-color: #bbf7d0; transform: none; }

    /* Status & Datasets */
    .status-card { padding: 12px 14px; margin-bottom: 14px; border-radius: var(--radius-md); }
    .status-title { font-size: 12px; font-weight: 600; }
    .status-detail { font-size: 12px; color: var(--muted); }
    .dataset-drop {
      min-height: 84px;
      margin: 10px 16px 14px;
      border: 1px dashed var(--line-strong);
      border-radius: var(--radius-md);
      background: var(--bg);
    }
    .dataset-drop strong { font-size: 12px; color: var(--ink); }
    .dataset-drop span { font-size: 11px; color: var(--muted); }
    .dataset-drop.drag-over {
      border-color: var(--ink);
      background: var(--soft);
      color: var(--ink);
      box-shadow: none;
    }
    .dataset-list { padding: 0 16px 16px; gap: 8px; }
    .dataset-row { padding: 10px 12px; border-radius: var(--radius-sm); border-color: var(--line); }
    .dataset-name { font-size: 12px; color: var(--ink); }
    .dataset-meta, .dataset-count { font-size: 11px; color: var(--muted); }

    /* Training Flow Overhaul */
    .train-bar {
      padding: 18px 20px !important;
      margin-bottom: 16px !important;
      background: #ffffff !important;
      border: 1px solid var(--line) !important;
      border-radius: var(--radius-md) !important;
    }
    .bar-fields {
      display: grid !important;
      grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
      gap: 14px 16px !important;
      align-items: start !important;
    }
    .bar-fields .field { margin-bottom: 0 !important; }
    .method-field { position: relative; }
    .method-btn {
      width: 100%;
      height: 36px;
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 0 10px;
      border: 1px solid var(--line);
      border-radius: var(--radius-sm);
      background: #ffffff;
      color: var(--ink);
      font-size: 13px;
      font-weight: 500;
      text-align: left;
    }
    .method-btn:hover { border-color: var(--line-strong); }
    .method-btn .dot { width: 7px; height: 7px; border-radius: 50%; flex: none; }
    .method-btn .caret { margin-left: auto; color: var(--muted); font-size: 11px; }
    .method-list {
      position: absolute;
      z-index: 30;
      top: calc(100% + 4px);
      left: 0;
      right: 0;
      margin: 0;
      padding: 4px;
      list-style: none;
      background: #ffffff;
      border: 1px solid var(--line);
      border-radius: var(--radius-md);
      box-shadow: var(--shadow-md);
    }
    .method-opt {
      display: grid;
      grid-template-columns: auto 1fr;
      gap: 2px 8px;
      align-items: center;
      padding: 8px 10px;
      border-radius: var(--radius-sm);
      cursor: pointer;
      color: var(--ink) !important;
    }
    .method-opt:hover, .method-opt[aria-selected="true"] { background: var(--soft); }
    .method-opt b { font-size: 12px; font-weight: 600; }
    .method-opt small { grid-column: 2; font-size: 11px; color: var(--muted); line-height: 1.4; }
    .method-hint { font-size: 11px; color: var(--muted); margin-top: 5px; line-height: 1.4; }

    .bar-actions {
      display: flex !important;
      align-items: center !important;
      justify-content: space-between !important;
      gap: 12px !important;
      margin-top: 16px !important;
      padding-top: 14px !important;
      border-top: 1px solid var(--line) !important;
    }
    .auto-chip { font-size: 12px; color: var(--muted); }

    .train-advanced {
      margin-top: 14px !important;
      border: 1px solid var(--line) !important;
      border-radius: var(--radius-md) !important;
      background: var(--bg) !important;
      overflow: hidden;
    }
    .train-advanced > summary {
      padding: 10px 14px !important;
      font-size: 12px !important;
      font-weight: 600 !important;
      color: var(--ink) !important;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .train-advanced .adv-sub { font-size: 11px; font-weight: 400; color: var(--muted); }
    .train-advanced .adv-body {
      padding: 14px !important;
      background: #ffffff;
      border-top: 1px solid var(--line);
    }
    .cpt-safety {
      padding: 12px 14px;
      margin-bottom: 14px;
      border: 1px solid var(--line);
      border-radius: var(--radius-sm);
      background: var(--bg);
    }
    .cpt-safety strong { font-size: 12px; color: var(--ink); }
    .cpt-safety p, .cpt-safety-note { font-size: 11px; color: var(--muted); margin: 4px 0 8px; line-height: 1.45; }

    /* Live Training Monitors */
    .train-monitors { margin-bottom: 16px !important; }
    .mon-head {
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 12px;
    }
    .status-chip {
      display: inline-flex;
      align-items: center;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      text-transform: capitalize;
    }
    .mon-meta { font-size: 12px; color: var(--muted); }
    .mon-grid {
      display: grid !important;
      grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
      gap: 12px !important;
    }
    .mon-card {
      background: #ffffff;
      border: 1px solid var(--line);
      border-radius: var(--radius-md);
      padding: 14px 16px;
      box-shadow: var(--shadow);
    }
    .mon-title {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 12px;
      font-weight: 600;
      color: var(--ink);
      margin-bottom: 8px;
    }
    .mon-value {
      font: 600 13px ui-monospace, SFMono-Regular, Menlo, monospace;
      font-variant-numeric: tabular-nums;
      color: var(--ink);
    }
    .mon-legend {
      display: flex;
      gap: 14px;
      margin-top: 8px;
      font-size: 11px;
      color: var(--muted);
    }
    .mon-legend i {
      display: inline-block;
      width: 12px;
      border-top: 2px solid currentColor;
      vertical-align: middle;
      margin-right: 5px;
    }
    .tiles {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
      gap: 10px;
      margin: 10px 0 14px;
    }
    .tile {
      padding: 10px 12px;
      background: var(--bg);
      border: 1px solid var(--line);
      border-radius: var(--radius-sm);
    }
    .tile span { display: block; font-size: 11px; color: var(--muted); }
    .tile b {
      display: block;
      margin-top: 4px;
      font: 600 14px ui-monospace, SFMono-Regular, Menlo, monospace;
      font-variant-numeric: tabular-nums;
      color: var(--ink);
    }
    .progress {
      height: 5px;
      background: var(--soft);
      border-radius: 999px;
      overflow: hidden;
      margin-bottom: 8px;
    }
    .progress i {
      display: block;
      height: 100%;
      width: 0;
      background: var(--ink);
      border-radius: 999px;
      transition: width 0.25s ease;
    }

    /* Metrics, Logs, Chat, Benchmarks */
    .metric-grid { gap: 12px; margin-bottom: 14px; }
    .metric { padding: 14px 16px; }
    .metric-label { font-size: 12px; color: var(--muted); }
    .metric-value { font-size: 22px; font-variant-numeric: tabular-nums; margin-top: 4px; }
    .metric-foot { font-size: 11px; color: var(--muted); }
    .meter i { background: var(--ink); }
    .log { font-size: 11px; line-height: 1.7; color: var(--ink-secondary); }
    .run-list { padding: 0 16px 14px; }
    .run-row { padding: 10px 12px; border-color: var(--line); }
    .run-name { font-size: 12px; color: var(--ink); }
    .run-meta, .run-id { font-size: 11px; color: var(--muted); }
    .continuum-panel {
      background: #ffffff !important;
      border-color: var(--line) !important;
    }
    .continuum-kicker { color: var(--muted) !important; font-size: 10px; }
    .continuum-toggle input:checked + .continuum-switch { background: var(--ink) !important; }
    .chat-side { padding: 14px 12px; background: #fafaf9; }
    .chat-top { height: 46px; }
    .chat-body { padding-top: 20px; }
    .bubble { font-size: 13px; line-height: 1.55; }
    .composer textarea { font-size: 13px; }
    .composer-wrap { padding-bottom: 12px; }
    .benchmark-grid { gap: 10px; margin: 12px 0 16px; }
    .benchmark-option { min-height: 96px; padding: 12px; border-radius: var(--radius-md); border-color: var(--line); }
    .benchmark-option.selected { border-color: var(--ink); box-shadow: none; background: var(--bg); }
    .benchmark-option strong { font-size: 12px; color: var(--ink); }
    .benchmark-option span { font-size: 11px; color: var(--muted); }
    .modal { padding: 20px; border-radius: var(--radius-lg); border-color: var(--line); box-shadow: var(--shadow-md); }
    .page-run .chat-card { border-radius: 0; }

    /* Collapsed Sidebar */
    .forge-sidebar-backdrop { display: none; }
    .app.forge-sidebar-collapsed { grid-template-columns: 64px minmax(0, 1fr) !important; }
    .forge-sidebar-collapsed .sidebar { padding: 14px 8px; }
    .forge-sidebar-collapsed .brand { justify-content: center; padding: 4px 0 16px; }
    .forge-sidebar-collapsed .brand > div,
    .forge-sidebar-collapsed .nav-label,
    .forge-sidebar-collapsed .nav .number,
    .forge-sidebar-collapsed .profile .person { display: none !important; }
    .forge-sidebar-collapsed .nav button { justify-content: center; padding: 9px 0; gap: 0; font-size: 0; }
    .forge-sidebar-collapsed .nav svg { width: 17px; height: 17px; }
    .forge-sidebar-collapsed .profile { justify-content: center; padding: 12px 0 2px; }

    /* Command Palette */
    .forge-command-overlay {
      position: fixed;
      inset: 0;
      z-index: 1000;
      display: flex;
      justify-content: center;
      align-items: flex-start;
      padding: min(14vh, 110px) 16px 20px;
      background: rgba(23, 23, 23, 0.35);
      backdrop-filter: blur(2px);
    }
    .forge-command-overlay[hidden] { display: none; }
    .forge-command-panel {
      width: min(540px, 100%);
      max-height: min(580px, 76vh);
      overflow: hidden;
      display: flex;
      flex-direction: column;
      background: #ffffff;
      border: 1px solid var(--line);
      border-radius: var(--radius-lg);
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.16);
    }
    .forge-command-search {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 12px 14px;
      border-bottom: 1px solid var(--line);
    }
    .forge-command-search svg { width: 16px; height: 16px; stroke: var(--muted); fill: none; stroke-width: 1.8; flex: none; }
    .forge-command-search input {
      width: 100%;
      border: 0;
      outline: 0;
      box-shadow: none !important;
      background: transparent;
      color: var(--ink);
      font-size: 13px;
    }
    .forge-command-search kbd {
      flex: none;
      color: var(--muted);
      border: 1px solid var(--line);
      border-radius: 4px;
      padding: 2px 5px;
      font: 10px ui-monospace, monospace;
    }
    .forge-command-results { overflow: auto; padding: 6px; }
    .forge-command-group {
      padding: 8px 8px 4px;
      color: var(--muted);
      font-size: 10px;
      font-weight: 600;
      letter-spacing: 0.06em;
      text-transform: uppercase;
    }
    .forge-command-item {
      width: 100%;
      display: flex;
      align-items: center;
      gap: 10px;
      border: 0;
      border-radius: var(--radius-sm);
      background: #ffffff;
      padding: 8px 10px;
      text-align: left;
      color: var(--ink);
    }
    .forge-command-item:hover, .forge-command-item[aria-selected="true"] { background: var(--soft); }
    .forge-command-icon {
      width: 26px;
      height: 26px;
      display: grid;
      place-items: center;
      border: 1px solid var(--line);
      border-radius: var(--radius-sm);
      color: var(--ink-secondary);
      font-size: 11px;
      flex: none;
    }
    .forge-command-copy { flex: 1; min-width: 0; }
    .forge-command-copy strong { display: block; font-size: 12px; font-weight: 600; }
    .forge-command-copy small { display: block; color: var(--muted); font-size: 11px; margin-top: 1px; }
    .forge-command-key { color: var(--muted); font: 10px ui-monospace, monospace; }
    .forge-command-empty { padding: 20px 12px; text-align: center; color: var(--muted); font-size: 12px; }
    .forge-command-footer {
      display: flex;
      gap: 14px;
      padding: 9px 14px;
      border-top: 1px solid var(--line);
      color: var(--muted);
      font-size: 11px;
    }
    .forge-command-footer kbd {
      border: 1px solid var(--line);
      border-radius: 4px;
      padding: 1px 4px;
      color: var(--ink-secondary);
      font: 10px ui-monospace, monospace;
    }

    @media (max-width: 1024px) {
      .bar-fields { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
      .mon-grid { grid-template-columns: 1fr !important; }
    }
    @media (max-width: 900px) {
      .app { grid-template-columns: 208px minmax(0, 1fr); }
      main { padding: 22px 20px 40px; }
    }
    @media (max-width: 640px) {
      .app { grid-template-columns: minmax(0, 1fr); }
      .sidebar { width: 232px; padding: 14px 10px; }
      .app.forge-sidebar-collapsed { grid-template-columns: minmax(0, 1fr) !important; }
      .forge-sidebar-collapsed .sidebar { padding: 14px 10px; }
      .forge-sidebar-collapsed .brand { justify-content: flex-start; padding: 4px 8px 16px; }
      .forge-sidebar-collapsed .brand > div,
      .forge-sidebar-collapsed .nav-label,
      .forge-sidebar-collapsed .nav .number,
      .forge-sidebar-collapsed .profile .person { display: initial !important; }
      .forge-sidebar-collapsed .nav button { justify-content: flex-start; padding: 7px 10px; gap: 10px; font-size: 13px; }
      .forge-sidebar-collapsed .nav svg { width: 15px; height: 15px; }
      .forge-sidebar-backdrop.visible { display: block; position: fixed; inset: 44px 0 0; z-index: 7; border: 0; background: rgba(23, 23, 23, 0.3); }
      .titlebar { padding: 0 10px; gap: 6px; }
      .forge-page-label, .forge-quick-open { display: none; }
      .bar-fields { grid-template-columns: 1fr !important; }
      .bar-actions { flex-direction: column; align-items: stretch !important; }
      main { padding: 18px 14px 32px; }
      .page h1 { font-size: 21px !important; }
      .steps { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 4px; }
      .step { flex-direction: column; justify-content: center; gap: 4px; padding: 6px 2px; font-size: 10px; text-align: center; }
    }
    @media (prefers-reduced-motion: reduce) {
      .sidebar, .page, .forge-shell-btn { transition: none !important; animation: none !important; }
    }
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
    pageLabel.textContent = "/ Prepare";
    if (title) title.insertAdjacentElement("afterend", pageLabel);

    var quick = document.createElement("button");
    quick.type = "button";
    quick.className = "forge-shell-btn forge-quick-open";
    quick.id = "forgeQuickOpen";
    quick.setAttribute("aria-haspopup", "dialog");
    quick.setAttribute("aria-controls", "forgeCommandOverlay");
    quick.setAttribute("aria-keyshortcuts", "Meta+K Control+K");
    quick.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.8" cy="10.8" r="6.3"/><path d="m16 16 4 4"/></svg><span>Search</span><kbd>⌘K</kbd>';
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
      pageLabel.textContent = "/ " + (heading ? heading.textContent.trim() : active.id.replace("page-",""));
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

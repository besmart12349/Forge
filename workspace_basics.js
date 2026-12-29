/* Forge workspace basics: overview dashboard, paired evaluation comparison, and list search. */
(function () {
  "use strict";
  if (window.__forgeWorkspaceBasics) return;
  window.__forgeWorkspaceBasics = true;

  var $ = function (selector, root) { return (root || document).querySelector(selector); };
  var $$ = function (selector, root) { return Array.prototype.slice.call((root || document).querySelectorAll(selector)); };
  var ACTIVE = new Set(["queued", "running", "paused", "canceling"]);
  var jobs = [];
  var overviewBusy = false;
  var overviewLast = 0;

  var style = document.createElement("style");
  style.id = "forge-workspace-basics-css";
  style.textContent = [
    ".forge-overview-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:11px;margin:17px 0}",
    ".forge-overview-stat{padding:13px 14px;border:1px solid #e4e8e1;border-radius:10px;background:#fff;min-width:0}",
    ".forge-overview-stat small{display:block;color:#8b958c;font-size:9px;font-weight:650;letter-spacing:.06em;text-transform:uppercase}",
    ".forge-overview-stat strong{display:block;margin-top:6px;color:#263129;font-size:23px;font-weight:650;letter-spacing:-.055em;line-height:1.1}",
    ".forge-overview-stat span{display:block;margin-top:5px;color:#929b93;font-size:9px;overflow-wrap:anywhere}",
    ".forge-overview-columns{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(260px,.85fr);gap:12px;align-items:start}",
    ".forge-overview-card{background:#fff;border:1px solid #e4e8e1;border-radius:11px;overflow:hidden;margin-bottom:12px}",
    ".forge-overview-card-head{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:12px 14px;border-bottom:1px solid #edf0eb}",
    ".forge-overview-card-head strong{font-size:10.5px;color:#354037;font-weight:650}",
    ".forge-overview-card-head span{font-size:9px;color:#929b93}",
    ".forge-overview-card-body{padding:12px 14px}",
    ".forge-overview-actions{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px}",
    ".forge-overview-action{display:flex;align-items:center;gap:8px;padding:10px;border:1px solid #e7ebe5;border-radius:8px;background:#fcfdfb;text-align:left;min-width:0;cursor:pointer}",
    ".forge-overview-action:hover{background:#f1f5ef;border-color:#d7e1d5}",
    ".forge-overview-action b{width:23px;height:23px;display:grid;place-items:center;border:1px solid #e4e9e2;border-radius:6px;background:#fff;color:#617363;font-size:10px;flex:none}",
    ".forge-overview-action span{min-width:0;color:#3c473e;font-size:9.5px;font-weight:600;overflow-wrap:anywhere}",
    ".forge-overview-action small{display:block;color:#929b93;font-size:8px;font-weight:400;margin-top:2px}",
    ".forge-overview-step{display:flex;align-items:center;gap:9px;padding:8px 0;border-bottom:1px solid #f0f2ef}",
    ".forge-overview-step:last-child{border-bottom:0;padding-bottom:0}",
    ".forge-overview-step:first-child{padding-top:0}",
    ".forge-overview-dot{width:19px;height:19px;display:grid;place-items:center;border-radius:50%;background:#f0f2ee;color:#7c887d;font-size:9px;flex:none}",
    ".forge-overview-step.done .forge-overview-dot{background:#e9f2e9;color:#47734e}",
    ".forge-overview-step-copy{flex:1;min-width:0}",
    ".forge-overview-step-copy strong{display:block;color:#48534a;font-size:9.5px;font-weight:600}",
    ".forge-overview-step-copy small{display:block;color:#929b93;font-size:8.5px;margin-top:2px}",
    ".forge-overview-step button{border:1px solid #e3e8e1;background:#fff;color:#607163;border-radius:6px;padding:5px 8px;font-size:8.5px}",
    ".forge-overview-health{display:flex;align-items:center;gap:8px;padding:8px 0;border-bottom:1px solid #f0f2ef;color:#69756b;font-size:9px}",
    ".forge-overview-health:last-child{border-bottom:0;padding-bottom:0}",
    ".forge-overview-led{width:7px;height:7px;border-radius:50%;background:#c3c9c3;flex:none}",
    ".forge-overview-led.good{background:#62916d}.forge-overview-led.warn{background:#c18b3e}.forge-overview-led.bad{background:#bb6254}",
    ".forge-overview-health span{margin-left:auto;color:#929b93;text-align:right;overflow-wrap:anywhere}",
    ".forge-overview-task{display:flex;align-items:center;gap:10px;padding:9px 0;border-bottom:1px solid #f0f2ef;min-width:0}",
    ".forge-overview-task:last-child{border-bottom:0;padding-bottom:0}",
    ".forge-overview-task-copy{flex:1;min-width:0}",
    ".forge-overview-task-copy strong{display:block;font-size:9.5px;color:#465147;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}",
    ".forge-overview-task-copy small{display:block;font-size:8.5px;color:#929b93;margin-top:3px}",
    ".forge-overview-task-state{font-size:8px;padding:3px 6px;border-radius:5px;background:#f0f2ee;color:#727e73;text-transform:capitalize;flex:none}",
    ".forge-overview-task-state.running{background:#edf3fb;color:#426c9b}.forge-overview-task-state.completed{background:#e9f2e9;color:#47734e}.forge-overview-task-state.failed{background:#fbedeb;color:#a94c40}",
    ".forge-overview-empty{padding:12px 9px;border:1px dashed #e4e9e2;border-radius:7px;text-align:center;color:#929b93;font-size:9px}",
    ".forge-overview-refresh{border:1px solid #e2e8e0;background:#fff;border-radius:6px;padding:5px 8px;color:#68766a;font-size:8.5px}",
    ".forge-list-tools{display:flex;align-items:center;gap:7px;margin:9px 15px 7px}",
    ".forge-list-search{height:29px;min-width:0;flex:1;border:1px solid #e5e9e3;border-radius:7px;background:#fff;padding:0 9px;color:#384239;font:10px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;outline:none}",
    ".forge-list-search:focus{border-color:#aec4ae;box-shadow:0 0 0 2px #72997418}",
    ".forge-list-count{font-size:8.5px;color:#929b93;white-space:nowrap}",
    ".forge-compare{margin:12px 12px 13px;padding:11px;border:1px solid #e6ebe4;border-radius:9px;background:#fcfdfb}",
    ".forge-compare-title{font-size:9.5px;font-weight:650;color:#465147;margin-bottom:3px}",
    ".forge-compare-copy{font-size:8.5px;line-height:1.45;color:#929b93;margin-bottom:9px}",
    ".forge-compare-controls{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr) auto;gap:7px;align-items:end}",
    ".forge-compare-controls label{display:block;min-width:0;color:#808a81;font-size:8px}",
    ".forge-compare-controls select{display:block;width:100%;height:30px;margin-top:4px;padding:0 6px;border:1px solid #e3e8e1;border-radius:6px;background:#fff;color:#3f4a41;font-size:8.5px;min-width:0}",
    ".forge-compare-controls button{height:30px;padding:0 10px;border:1px solid #d7e3d6;border-radius:6px;background:#eef4ed;color:#47634b;font-size:8.5px;font-weight:650;white-space:nowrap}",
    ".forge-compare-controls button:disabled{opacity:.45;cursor:not-allowed}",
    ".forge-compare-result{margin-top:9px;padding:9px;border-radius:7px;background:#f1f4ef;color:#68746a;font-size:8.5px;line-height:1.55;overflow-wrap:anywhere}",
    ".forge-compare-result strong{display:block;color:#344337;font-size:13px;letter-spacing:-.025em;margin-bottom:2px}",
    ".forge-compare-result.error{background:#fbefed;color:#a94c40}",
    "@media(max-width:900px){.forge-overview-columns{grid-template-columns:minmax(0,1fr)}.forge-overview-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}",
    "@media(max-width:600px){.forge-overview-actions{grid-template-columns:repeat(2,minmax(0,1fr))}.forge-compare-controls{grid-template-columns:1fr 1fr}.forge-compare-controls button{grid-column:1/-1}.forge-list-tools{margin-left:11px;margin-right:11px}}"
  ].join("");
  document.head.appendChild(style);

  function node(tag, className, text) {
    var el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }
  function fmt(n) { return (Number(n) || 0).toLocaleString(); }
  function safeApi(path) {
    return fetch(path, { headers: { Accept: "application/json" } }).then(function (response) {
      return response.json().catch(function () { return {}; }).then(function (data) {
        if (!response.ok) throw new Error(data.detail || ("Request failed (" + response.status + ")"));
        return data;
      });
    });
  }
  function nav(name) { if (typeof window.go === "function") window.go(name); }
  function addAction(parent, title, detail, symbol, page) {
    var button = node("button", "forge-overview-action");
    button.type = "button";
    var mark = node("b", "", symbol);
    var copy = node("span", "", title);
    copy.appendChild(node("small", "", detail));
    button.append(mark, copy);
    button.addEventListener("click", function () { nav(page); });
    parent.appendChild(button);
  }
  function stat(parent, label, value, detail) {
    var card = node("div", "forge-overview-stat");
    card.append(node("small", "", label), node("strong", "", value), node("span", "", detail));
    parent.appendChild(card);
  }
  function card(parent, title, subtitle, action) {
    var wrap = node("section", "forge-overview-card");
    var head = node("div", "forge-overview-card-head");
    head.append(node("strong", "", title), node("span", "", subtitle || ""));
    if (action) head.appendChild(action);
    var body = node("div", "forge-overview-card-body");
    wrap.append(head, body); parent.appendChild(wrap);
    return body;
  }
  function makePage() {
    var main = $("main"), prepare = $("#page-prepare"), navList = $(".sidebar .nav");
    if (!main || !prepare || !navList || $("#page-overview")) return false;

    var button = node("button", "", "");
    button.type = "button"; button.dataset.page = "overview";
    button.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3.5" y="3.5" width="7" height="7" rx="1.4"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.4"/><rect x="3.5" y="13.5" width="7" height="7" rx="1.4"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.4"/></svg><span>Overview</span>';
    button.addEventListener("click", function () {
      var sidebar = $("#sidebar"), backdrop = $(".forge-sidebar-backdrop");
      if (sidebar) sidebar.classList.remove("open");
      if (backdrop) backdrop.classList.remove("visible");
      nav("overview");
    });
    navList.insertBefore(button, navList.querySelector("[data-page]"));

    var page = node("section", "page", "");
    page.id = "page-overview";
    var head = node("div", "page-head");
    var headCopy = node("div");
    headCopy.append(node("div", "eyebrow", "Foundation · Forge workspace"), node("h1", "", "Overview"), node("div", "sub", "Your models, training data, active work, and evaluation results in one place."));
    var headActions = node("div", "button-row");
    var refresh = node("button", "btn", "Refresh");
    refresh.type = "button"; refresh.addEventListener("click", function () { refreshOverview(true); });
    headActions.appendChild(refresh); head.append(headCopy, headActions);
    var stats = node("div", "forge-overview-grid"); stats.id = "forgeOverviewStats";
    var columns = node("div", "forge-overview-columns");
    var left = node("div"); var right = node("div");
    var actions = card(left, "Quick actions", "Continue your workflow");
    var actionGrid = node("div", "forge-overview-actions");
    addAction(actionGrid, "Prepare data", "Upload and validate datasets", "+", "prepare");
    addAction(actionGrid, "Train a model", "Configure a new fine-tune", "T", "train");
    addAction(actionGrid, "Open Chat", "Talk to a local or connected model", "↗", "run");
    addAction(actionGrid, "Evaluate", "Measure model performance", "E", "evaluate");
    addAction(actionGrid, "Connections", "Manage models and runtimes", "⌘", "compute");
    addAction(actionGrid, "Export", "Fuse, quantize, or publish", "↓", "export");
    actions.appendChild(actionGrid);

    var workflow = card(left, "Workflow checklist", "Five steps from data to delivery");
    workflow.id = "forgeOverviewWorkflow";
    var health = card(right, "System status", "Local environment");
    health.id = "forgeOverviewHealth";
    var active = card(right, "Active work", "Live jobs and downloads");
    active.id = "forgeOverviewActive";
    var recent = card(left, "Recent work", "Latest training, evaluation, and export runs");
    recent.id = "forgeOverviewRecent";
    columns.append(left, right);
    page.append(head, stats, columns);
    main.insertBefore(page, prepare);
    return true;
  }

  function setMetricStats(data) {
    var root = $("#forgeOverviewStats"); if (!root) return;
    root.replaceChildren();
    var datasets = data.datasets || [];
    var examples = datasets.reduce(function (sum, item) { return sum + (Number(item.examples) || 0); }, 0);
    var cache = data.cache || {};
    var models = Array.isArray(cache.models) ? cache.models.filter(function (item) { return item.complete; }).length : null;
    var allJobs = data.jobs || [];
    var adapters = allJobs.filter(function (job) { return job.kind === "training" && job.status === "completed" && job.adapter_path; }).length;
    var evaluations = allJobs.filter(function (job) { return job.kind === "evaluation" && job.status === "completed"; }).length;
    stat(root, "Datasets", fmt(datasets.length), fmt(examples) + " validated examples");
    stat(root, "Cached models", models === null ? "—" : fmt(models), models === null ? "Cache information unavailable" : "Complete local model downloads");
    stat(root, "Adapters", fmt(adapters), "Completed training runs");
    stat(root, "Evaluations", fmt(evaluations), "Completed benchmark runs");
  }
  function setWorkflow(data) {
    var root = $("#forgeOverviewWorkflow"); if (!root) return;
    var body = root; if (!body) return;
    body.replaceChildren();
    var datasets = data.datasets || [], allJobs = data.jobs || [];
    var hasModel = Boolean($("#baseModel") && $("#baseModel").value.trim());
    var hasTraining = allJobs.some(function (job) { return job.kind === "training" && job.status === "completed" && job.adapter_path; });
    var hasChat = false; try { hasChat = localStorage.getItem("forge.chatHasRun") === "true"; } catch (_) {}
    var hasEval = allJobs.some(function (job) { return job.kind === "evaluation" && job.status === "completed"; });
    var hasExport = allJobs.some(function (job) { return job.kind === "export" && job.status === "completed"; });
    var items = [
      { name: "Prepare data", detail: datasets.length ? datasets.length + " dataset(s) validated" : "Upload a dataset to get started", done: datasets.length > 0, page: "prepare" },
      { name: "Choose a base model", detail: hasModel ? $("#baseModel").value.trim() : "Select a model for training", done: hasModel, page: "prepare" },
      { name: "Train an adapter", detail: hasTraining ? "A completed adapter is ready" : "Configure and start a training run", done: hasTraining, page: "train" },
      { name: "Evaluate quality", detail: hasEval ? "Benchmark results are available" : "Run a benchmark against your model", done: hasEval, page: "evaluate" },
      { name: "Export model", detail: hasExport ? "A completed export is available" : "Deliver your trained model", done: hasExport, page: "export" }
    ];
    items.forEach(function (item, index) {
      var row = node("div", "forge-overview-step" + (item.done ? " done" : ""));
      var dot = node("span", "forge-overview-dot", item.done ? "✓" : String(index + 1));
      var copy = node("span", "forge-overview-step-copy");
      copy.append(node("strong", "", item.name), node("small", "", item.detail));
      var open = node("button", "", "Open");
      open.type = "button"; open.addEventListener("click", function () { nav(item.page); });
      row.append(dot, copy, open); body.appendChild(row);
    });
  }
  function setHealth(data) {
    var root = $("#forgeOverviewHealth"); if (!root) return;
    var body = root; body.replaceChildren();
    var status = data.status || {};
    var isApple = /darwin|mac/i.test(String(status.platform || ""));
    var lines = [
      { label: "Forge backend", value: data.status ? (status.version ? "Connected · v" + status.version : "Connected") : "Unavailable", state: data.status ? "good" : "warn" },
      { label: "Host platform", value: status.platform || "Unavailable", state: status.platform ? "good" : "warn" },
      { label: "MLX-LM", value: status.mlxInstalled ? "Installed" : "Not installed", state: status.mlxInstalled ? "good" : (isApple ? "warn" : "warn") },
      { label: "Metal access", value: status.metalAvailable ? "Available" : (isApple ? "Unavailable" : "Not applicable"), state: status.metalAvailable ? "good" : (isApple ? "warn" : "good") }
    ];
    lines.forEach(function (item) {
      var row = node("div", "forge-overview-health");
      row.append(node("i", "forge-overview-led " + item.state), node("b", "", item.label), node("span", "", item.value));
      body.appendChild(row);
    });
  }
  function setActive(data) {
    var body = $("#forgeOverviewActive"); if (!body) return;
    body.replaceChildren();
    var activeJobs = (data.jobs || []).filter(function (job) { return ACTIVE.has(job.status); });
    var downloads = (data.downloads || []).filter(function (item) { return item.status === "downloading"; });
    var entries = activeJobs.map(function (job) { return { title: job.model || job.format || "Forge task", detail: (job.kind || "job") + " · " + (job.current_stage || job.status) + (job.progress != null ? " · " + Number(job.progress).toFixed(0) + "%" : ""), status: job.status, page: job.kind === "evaluation" ? "evaluate" : job.kind === "export" ? "export" : "train" }; });
    downloads.forEach(function (item) { entries.push({ title: item.model || "Model download", detail: "download · " + (Number(item.percent) || 0).toFixed(0) + "%", status: item.status, page: "compute" }); });
    if (!entries.length) { body.appendChild(node("div", "forge-overview-empty", "No active work. Start a run or download a model to see live progress here.")); return; }
    entries.slice(0, 6).forEach(function (item) {
      var row = node("div", "forge-overview-task");
      var copy = node("div", "forge-overview-task-copy");
      copy.append(node("strong", "", item.title), node("small", "", item.detail));
      var state = node("span", "forge-overview-task-state " + item.status, item.status);
      var open = node("button", "forge-overview-refresh", "View");
      open.type = "button"; open.addEventListener("click", function () { nav(item.page); });
      row.append(copy, state, open); body.appendChild(row);
    });
  }
  function setRecent(data) {
    var body = $("#forgeOverviewRecent"); if (!body) return;
    body.replaceChildren();
    var items = (data.jobs || []).slice().sort(function (a, b) {
      return String(b.started_at || b.created_at || "").localeCompare(String(a.started_at || a.created_at || ""));
    }).slice(0, 6);
    if (!items.length) { body.appendChild(node("div", "forge-overview-empty", "No runs yet. Your training, evaluation, and export history will appear here.")); return; }
    items.forEach(function (item) {
      var kind = item.kind === "training" ? "Training" : item.kind === "evaluation" ? "Evaluation" : item.kind === "export" ? "Export" : "Task";
      var row = node("div", "forge-overview-task");
      var copy = node("div", "forge-overview-task-copy");
      copy.append(node("strong", "", (item.model || item.format || kind) + " · " + kind), node("small", "", (item.benchmark || item.format || item.id || "") + " · " + (item.started_at || item.created_at || "").replace("T", " ").slice(0, 16)));
      var state = node("span", "forge-overview-task-state " + (item.status || ""), item.status || "unknown");
      var open = node("button", "forge-overview-refresh", "Open");
      open.type = "button"; open.addEventListener("click", function () { nav(item.kind === "evaluation" ? "evaluate" : item.kind === "export" ? "export" : "train"); });
      row.append(copy, state, open); body.appendChild(row);
    });
  }
  async function refreshOverview(force) {
    var now = Date.now();
    if (overviewBusy || (!force && now - overviewLast < 10000)) return;
    if (document.visibilityState === "hidden") return;
    overviewBusy = true;
    var refreshButton = $("#page-overview .page-head .btn");
    if (refreshButton) { refreshButton.disabled = true; refreshButton.textContent = "Refreshing…"; }
    try {
      var results = await Promise.allSettled([
        safeApi("/api/status"), safeApi("/api/datasets"), safeApi("/api/cache"),
        safeApi("/api/jobs"), safeApi("/api/downloads")
      ]);
      var data = {};
      if (results[0].status === "fulfilled") data.status = results[0].value;
      if (results[1].status === "fulfilled") data.datasets = results[1].value.datasets || [];
      if (results[2].status === "fulfilled") data.cache = results[2].value;
      if (results[3].status === "fulfilled") data.jobs = results[3].value.jobs || [];
      if (results[4].status === "fulfilled") data.downloads = results[4].value.downloads || [];
      jobs = data.jobs || jobs;
      setMetricStats(data); setWorkflow(data); setHealth(data); setActive(data); setRecent(data);
      var failed = results.some(function (result) { return result.status === "rejected"; });
      var healthBody = $("#forgeOverviewHealth");
      var title = healthBody && healthBody.parentNode.querySelector(".forge-overview-card-head span");
      if (title) title.textContent = failed ? "Some status sources unavailable" : "Updated just now";
      overviewLast = Date.now();
    } catch (error) {
      var active = $("#forgeOverviewActive");
      if (active) { active.replaceChildren(node("div", "forge-overview-empty", error.message || "Could not load workspace information.")); }
    } finally {
      overviewBusy = false;
      if (refreshButton) { refreshButton.disabled = false; refreshButton.textContent = "Refresh"; }
    }
  }

  function installSearch(listSelector, label, placeholder) {
    var list = $(listSelector);
    if (!list || !list.parentNode || list.dataset.forgeSearchInstalled) return;
    list.dataset.forgeSearchInstalled = "1";
    var tools = node("div", "forge-list-tools");
    var input = node("input", "forge-list-search");
    input.type = "search"; input.placeholder = placeholder; input.setAttribute("aria-label", placeholder);
    var count = node("span", "forge-list-count", "");
    var noMatches = node("div", "empty forge-search-empty", "No matching items.");
    noMatches.hidden = true;
    tools.append(input, count);
    list.parentNode.insertBefore(tools, list);
    list.appendChild(noMatches);
    function apply() {
      var term = input.value.trim().toLowerCase(), rows = $$(".dataset-row", list), shown = 0;
      rows.forEach(function (row) {
        var match = !term || row.textContent.toLowerCase().indexOf(term) !== -1;
        row.hidden = !match; if (match) shown++;
      });
      var total = rows.length;
      count.textContent = term ? shown + " of " + total : total + " items";
      var empty = $(".empty:not(.forge-search-empty)", list);
      if (empty) empty.hidden = Boolean(term);
      noMatches.hidden = !term || shown > 0;
    }
    input.addEventListener("input", apply);
    var observer = new MutationObserver(apply);
    observer.observe(list, { childList: true, subtree: true });
    apply();
  }

  function setupCompare() {
    var history = $("#evalHistory");
    if (!history || history.dataset.compareInstalled) return;
    history.dataset.compareInstalled = "1";
    var panel = node("div", "forge-compare");
    panel.appendChild(node("div", "forge-compare-title", "Compare evaluation runs"));
    panel.appendChild(node("div", "forge-compare-copy", "Compare two completed runs on the same benchmark and sample count. Forge matches examples item by item."));
    var controls = node("div", "forge-compare-controls");
    function field(labelText) {
      var label = node("label", "", labelText);
      var select = node("select");
      label.appendChild(select); return { label: label, select: select };
    }
    var aField = field("Run A"), bField = field("Run B");
    var compare = node("button", "", "Compare");
    compare.type = "button"; compare.disabled = true;
    controls.append(aField.label, bField.label, compare);
    var result = node("div", "forge-compare-result", "Select two eligible evaluations to compare their paired accuracy.");
    result.setAttribute("role", "status"); result.setAttribute("aria-live", "polite");
    panel.append(controls, result);
    history.insertAdjacentElement("afterend", panel);

    var completed = [];
    function eligible(job) {
      return job && job.kind === "evaluation" && job.status === "completed" && job.benchmark && job.benchmark !== "suite" && job.max_samples != null;
    }
    function display(job) {
      var score = job.results && job.results.score != null ? Number(job.results.score).toFixed(1) + "%" : (job.score != null ? Number(job.score).toFixed(1) + "%" : "scored");
      return (job.model || "Model") + " · " + job.benchmark + " · " + score + " · " + String(job.id || "").slice(0, 8);
    }
    function option(select, value, label) {
      var opt = document.createElement("option"); opt.value = value; opt.textContent = label; select.appendChild(opt);
    }
    function fillB() {
      var chosenA = completed.find(function (job) { return job.id === aField.select.value; });
      var candidates = chosenA ? completed.filter(function (job) {
        return job.id !== chosenA.id && job.benchmark === chosenA.benchmark && String(job.max_samples) === String(chosenA.max_samples);
      }) : [];
      var prior = bField.select.value;
      bField.select.replaceChildren();
      candidates.forEach(function (job) { option(bField.select, job.id, display(job)); });
      if (candidates.some(function (job) { return job.id === prior; })) bField.select.value = prior;
      compare.disabled = !chosenA || candidates.length === 0;
      if (!candidates.length) result.textContent = "A paired comparison needs another completed run of the same benchmark with the same sample count.";
      else result.textContent = "Select two eligible evaluations to compare their paired accuracy.";
    }
    function fillA() {
      var prior = aField.select.value;
      aField.select.replaceChildren();
      completed.forEach(function (job) { option(aField.select, job.id, display(job)); });
      if (completed.some(function (job) { return job.id === prior; })) aField.select.value = prior;
      fillB();
    }
    aField.select.addEventListener("change", fillB);
    compare.addEventListener("click", async function () {
      if (compare.disabled) return;
      compare.disabled = true; compare.textContent = "Comparing…"; result.classList.remove("error");
      try {
        var url = "/api/evaluations/compare?a=" + encodeURIComponent(aField.select.value) + "&b=" + encodeURIComponent(bField.select.value);
        var data = await safeApi(url), stats = data.comparison || {};
        var delta = Number(stats.difference_points || 0), ci = Array.isArray(stats.difference_ci95_points) ? stats.difference_ci95_points : [0, 0];
        var sign = delta > 0 ? "+" : "";
        var direction = delta > 0 ? "Run A scored higher" : delta < 0 ? "Run B scored higher" : "Equal observed accuracy";
        var p = Number(stats.p_value);
        var inference = Number.isFinite(p) ? (p < 0.05 ? "The paired difference is statistically distinguishable at the 5% level." : "The paired difference is not statistically distinguishable at the 5% level.") : "Significance could not be calculated.";
        result.replaceChildren(node("strong", "", sign + delta.toFixed(2) + " percentage points (A − B)"));
        result.append(node("div", "", direction + " · paired 95% interval [" + Number(ci[0]).toFixed(2) + ", " + Number(ci[1]).toFixed(2) + "] points"), node("div", "", fmt(stats.paired_examples) + " paired examples · exact McNemar p = " + (Number.isFinite(p) ? p.toFixed(6) : "n/a")), node("div", "", inference));
        if (stats.unmatched_examples) result.appendChild(node("div", "", fmt(stats.unmatched_examples) + " unmatched examples were excluded."));
      } catch (error) {
        result.classList.add("error"); result.textContent = error.message || "Comparison failed.";
      } finally { compare.disabled = false; compare.textContent = "Compare"; }
    });

    var lastOptionsSignature = "";
    async function refreshOptions() {
      try {
        var data = await safeApi("/api/jobs");
        completed = (data.jobs || []).filter(eligible).sort(function (a, b) {
          return String(b.started_at || b.created_at || "").localeCompare(String(a.started_at || a.created_at || ""));
        });
        var signature = completed.map(function (job) { return [job.id, job.status, job.score, job.results && job.results.score].join("|"); }).join(";");
        if (signature === lastOptionsSignature) return;
        lastOptionsSignature = signature;
        fillA();
        if (!completed.length) result.textContent = "Completed individual benchmark runs will appear here. Suite runs cannot be paired in this view.";
      } catch (_) { result.textContent = "Evaluation history is unavailable while the backend is offline."; }
    }
    refreshOptions();
    var historySnapshot = history.textContent;
    var observer = new MutationObserver(function () {
      var next = history.textContent;
      if (next !== historySnapshot) { historySnapshot = next; refreshOptions(); }
    });
    observer.observe(history, { childList: true, subtree: true });
  }

  function init() {
    if (!makePage()) return;
    installSearch("#datasetList", "datasets", "Search datasets…");
    installSearch("#cacheList", "models", "Search cached models…");
    setupCompare();
    var originalGo = window.go;
    if (typeof originalGo === "function") {
      window.go = function (name) {
        originalGo(name);
        try { localStorage.setItem("forge.lastPage", name); } catch (_) {}
        var activePage = $(".page.active");
        var heading = activePage && $("h1", activePage);
        var pageLabel = $(".forge-page-label");
        if (pageLabel) pageLabel.textContent = "· " + (heading ? heading.textContent.trim() : String(name || ""));
        if (name === "overview") refreshOverview(false);
      };
    }
    var last = null;
    try { last = localStorage.getItem("forge.lastPage"); } catch (_) {}
    var valid = ["overview", "prepare", "train", "run", "evaluate", "compute", "export", "models", "data-lab", "experiments", "playground", "system"];
    nav(valid.indexOf(last) >= 0 ? last : "overview");
    refreshOverview(true);
    document.addEventListener("visibilitychange", function () { if (!document.hidden && $("#page-overview.active")) refreshOverview(false); });
    window.addEventListener("focus", function () { if ($("#page-overview.active")) refreshOverview(false); });
    window.setInterval(function () { if ($("#page-overview.active")) refreshOverview(false); }, 20000);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

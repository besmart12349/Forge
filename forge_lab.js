/* Forge Lab · model registry, dataset intelligence, experiment history, and training workflow utilities. */
(function () {
  "use strict";
  if (window.__forgeLab) return;
  window.__forgeLab = true;

  var $ = function (selector, root) { return (root || document).querySelector(selector); };
  var $$ = function (selector, root) { return Array.prototype.slice.call((root || document).querySelectorAll(selector)); };
  var state = { models: [], datasets: [], experiments: [], selectedModel: null, selectedExperiment: null };
  var prefIds = ["trainModel","trainDataset","iterations","batchSize","learningRate","fineTuneType","trainingMode","maxSeqLength","saveEvery","trainSeed","numLayers","stepsPerReport","validationFraction","stepsPerEval","gradCheckpoint","reasoningTraining","reasoningEmphasis","computeTarget"];
  var undoStack = [], redoStack = [], lastSnapshot = null;
  var PREF_KEY = "forge.lab.trainingPreferences.v1";

  var style = document.createElement("style");
  style.id = "forge-lab-css";
  style.textContent = [
    ".fl-page-head{display:flex;justify-content:space-between;align-items:flex-end;gap:12px;margin-bottom:17px}",
    ".fl-page-head h1{margin:0;font-size:27px;letter-spacing:-.055em;color:#252e27}",
    ".fl-eyebrow{font-size:9px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:#97a197;margin-bottom:6px}",
    ".fl-sub{max-width:75ch;margin-top:6px;color:#858f86;font-size:10.5px;line-height:1.55}",
    ".fl-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;align-items:start}",
    ".fl-card{min-width:0;margin-bottom:12px;border:1px solid #e4e9e2;border-radius:11px;background:#fff;overflow:hidden;box-shadow:0 1px 2px #1a241a08}",
    ".fl-card-head{display:flex;align-items:center;justify-content:space-between;gap:9px;padding:12px 14px;border-bottom:1px solid #edf0eb}",
    ".fl-card-head strong{display:block;color:#39443b;font-size:10.5px;font-weight:650}",
    ".fl-card-head small{display:block;color:#929b93;font-size:8.5px;margin-top:3px}",
    ".fl-card-body{padding:13px 14px}",
    ".fl-stat-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;margin:14px 0}",
    ".fl-stat{padding:12px;border:1px solid #e4e9e2;border-radius:9px;background:#fff;min-width:0}",
    ".fl-stat small{display:block;color:#919b92;text-transform:uppercase;font-size:8px;letter-spacing:.08em;font-weight:650}",
    ".fl-stat strong{display:block;color:#303b32;font-size:20px;letter-spacing:-.05em;margin-top:5px}",
    ".fl-stat span{display:block;color:#98a098;font-size:8px;margin-top:3px;overflow-wrap:anywhere}",
    ".fl-btn{min-height:30px;padding:6px 10px;border:1px solid #e1e7df;border-radius:7px;background:#fff;color:#5f6d62;font-size:9px;font-weight:600;cursor:pointer}",
    ".fl-btn:hover{background:#f2f5f0;border-color:#cfdbcd}.fl-btn.primary{background:#eaf2e9;color:#456449;border-color:#d4e2d2}.fl-btn:disabled{opacity:.45;cursor:not-allowed}",
    ".fl-btn.danger{color:#a64f44}.fl-button-row{display:flex;gap:6px;align-items:center;flex-wrap:wrap}",
    ".fl-input,.fl-select,.fl-textarea{width:100%;height:31px;padding:0 8px;border:1px solid #e3e8e1;border-radius:6px;background:#fff;color:#3b463d;font:10px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;outline:none;min-width:0}",
    ".fl-textarea{height:auto;min-height:68px;padding:8px;resize:vertical;line-height:1.5}",
    ".fl-input:focus,.fl-select:focus,.fl-textarea:focus{border-color:#a9c0aa;box-shadow:0 0 0 2px #709b7519}",
    ".fl-field{display:grid;gap:4px;min-width:0}.fl-field label{color:#879187;font-size:8.5px;font-weight:600}",
    ".fl-fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px;margin-bottom:10px}",
    ".fl-muted{font-size:9px;color:#909a91;line-height:1.5}.fl-mono{font:8.5px ui-monospace,SFMono-Regular,Menlo,monospace;color:#929b93;overflow-wrap:anywhere}",
    ".fl-list{display:grid;gap:6px}.fl-row{display:flex;align-items:center;gap:9px;padding:9px;border:1px solid #ebefea;border-radius:8px;background:#fcfdfb;min-width:0}",
    ".fl-row.selected{border-color:#b9cdb8;background:#f2f6f1}.fl-row-main{flex:1;min-width:0}.fl-row-main strong{display:block;color:#3c483e;font-size:9.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.fl-row-main small{display:block;margin-top:3px;color:#939d94;font-size:8px;overflow-wrap:anywhere}",
    ".fl-chip{display:inline-flex;align-items:center;border-radius:5px;padding:3px 6px;background:#f0f3ef;color:#69776c;font-size:8px;white-space:nowrap}.fl-chip.good{background:#eaf3eb;color:#4c7652}.fl-chip.warn{background:#fff3e3;color:#8b6b36}.fl-chip.bad{background:#fbedeb;color:#a84e42}",
    ".fl-kv{display:grid;grid-template-columns:120px minmax(0,1fr);gap:7px;padding:6px 0;border-bottom:1px solid #f0f2ef;font-size:9px}.fl-kv:last-child{border-bottom:0}.fl-kv span:first-child{color:#929b93}.fl-kv span:last-child{color:#455047;overflow-wrap:anywhere}",
    ".fl-empty{padding:13px;border:1px dashed #e3e9e1;border-radius:8px;text-align:center;color:#949e95;font-size:9px;line-height:1.5}",
    ".fl-result{margin-top:9px;padding:10px;border:1px solid #e5ebe3;border-radius:8px;background:#f9fbf8;color:#677369;font-size:9px;line-height:1.55;overflow-wrap:anywhere}.fl-result strong{color:#354338}",
    ".fl-tag-input{display:flex;gap:6px;align-items:center}.fl-check-row{display:flex;align-items:center;gap:7px;color:#657166;font-size:9px}",
    ".fl-table{width:100%;border-collapse:collapse;font-size:9px}.fl-table th,.fl-table td{padding:8px 7px;text-align:left;border-bottom:1px solid #edf0eb;vertical-align:top}.fl-table th{color:#929c93;font-weight:650;font-size:8px}.fl-table td{color:#566258}.fl-table tr:last-child td{border-bottom:0}",
    ".fl-bar{height:6px;border-radius:9px;background:#edf0eb;overflow:hidden}.fl-bar i{display:block;height:100%;border-radius:9px;background:#668a6a}",
    ".fl-search-button{margin-left:4px}.fl-search-overlay{position:fixed;inset:0;z-index:1001;display:grid;place-items:start center;padding:12vh 12px 20px;background:#16201855;backdrop-filter:blur(5px)}.fl-search-overlay[hidden]{display:none}",
    ".fl-search-panel{width:min(560px,100%);border:1px solid #dfe6de;border-radius:12px;background:#fff;box-shadow:0 24px 70px #10181040;overflow:hidden}",
    ".fl-search-input{height:48px;width:100%;padding:0 15px;border:0;outline:none;font-size:13px;color:#313d33}.fl-search-results{max-height:55vh;overflow:auto;padding:6px}.fl-search-result{display:flex;justify-content:space-between;gap:8px;width:100%;padding:9px 10px;border:0;border-radius:7px;background:#fff;text-align:left;color:#455147;font-size:10px}.fl-search-result:hover{background:#f1f5ef}.fl-search-result small{color:#929b93;font-size:8px}.fl-search-footer{padding:8px 12px;border-top:1px solid #eef1ed;color:#9aa29a;font-size:8px}",
    ".fl-template-bar{display:flex;align-items:center;gap:7px;flex-wrap:wrap}.fl-template-bar select{max-width:230px}",
    "@media(max-width:900px){.fl-stat-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.fl-grid{grid-template-columns:minmax(0,1fr)}}",
    "@media(max-width:600px){.fl-page-head{align-items:flex-start;flex-direction:column}.fl-page-head h1{font-size:24px}.fl-stat-grid{gap:7px}.fl-stat{padding:10px}.fl-kv{grid-template-columns:95px minmax(0,1fr)}.fl-fields{grid-template-columns:minmax(0,1fr)}}"
  ].join("");
  document.head.appendChild(style);

  function el(tag, cls, text) {
    var item = document.createElement(tag);
    if (cls) item.className = cls;
    if (text !== undefined && text !== null) item.textContent = String(text);
    return item;
  }
  function button(text, handler, cls) {
    var b = el("button", "fl-btn" + (cls ? " " + cls : ""), text);
    b.type = "button";
    if (handler) b.addEventListener("click", handler);
    return b;
  }
  function api(path, options) {
    return fetch(path, options || {}).then(function (response) {
      return response.json().catch(function () { return {}; }).then(function (data) {
        if (!response.ok) throw new Error(data.detail || ("Request failed (" + response.status + ")"));
        return data;
      });
    });
  }
  function toast(message, type) {
    if (typeof window.toast === "function") window.toast(message, type || "info");
    else console.log("[Forge]", message);
  }
  function jsonPost(path, method, body) {
    return api(path, { method: method || "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  }
  function card(parent, title, subtitle) {
    var root = el("section", "fl-card");
    var head = el("div", "fl-card-head");
    var copy = el("div");
    copy.append(el("strong", "", title), el("small", "", subtitle || ""));
    head.appendChild(copy);
    var body = el("div", "fl-card-body");
    root.append(head, body); parent.appendChild(root);
    return body;
  }
  function stat(parent, label, value, detail) {
    var root = el("div", "fl-stat");
    root.append(el("small", "", label), el("strong", "", value), el("span", "", detail || ""));
    parent.appendChild(root);
  }
  function kv(parent, key, value) {
    var row = el("div", "fl-kv");
    row.append(el("span", "", key), el("span", "", value === null || value === undefined || value === "" ? "—" : String(value)));
    parent.appendChild(row);
  }
  function formatBytes(value) {
    var n = Number(value) || 0;
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
    if (n < 1024 * 1024 * 1024) return (n / 1048576).toFixed(1) + " MB";
    return (n / 1073741824).toFixed(2) + " GB";
  }
  function navigate(name) {
    if (typeof window.go === "function") window.go(name);
    else {
      $$(".page").forEach(function (p) { p.classList.toggle("active", p.id === "page-" + name); });
    }
    var sidebar = $("#sidebar"), backdrop = $(".forge-sidebar-backdrop");
    if (sidebar) sidebar.classList.remove("open");
    if (backdrop) backdrop.classList.remove("visible");
  }
  var NAV_ICON_PATHS = {
    "models": '<path d="M12 3 3 8l9 5 9-5-9-5z"/><path d="m3 13 9 5 9-5"/>',
    "data-lab": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "experiments": '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4a2 2 0 0 0 1.8-3l-5-9V3"/><path d="M7.5 15h9"/>',
    "moe-builder": '<circle cx="6" cy="6" r="2"/><circle cx="6" cy="18" r="2"/><circle cx="18" cy="12" r="2"/><path d="M6 8v8M8 6.5c5 0 8 2.5 8 4.5"/>',
    "playground": '<path d="M12 3l1.8 4.2L18 9l-4.2 1.8L12 15l-1.8-4.2L6 9l4.2-1.8z"/><path d="M19 15l.8 1.9L22 18l-2.2 1.1L19 21l-.8-1.9L16 18l2.2-1.1z"/>',
    "system": '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>'
  };
  function navIconSvg(name) {
    var inner = NAV_ICON_PATHS[name] || '<circle cx="12" cy="12" r="8"/>';
    return '<svg viewBox="0 0 24 24" aria-hidden="true">' + inner + '</svg>';
  }
  function addPage(name, label, eyebrow, description) {
    var main = $("main"), nav = $(".sidebar .nav");
    if (!main || !nav) return null;
    if ($("#page-" + name)) return $("#page-" + name);
    var item = document.createElement("button");
    item.type = "button"; item.dataset.page = name; item.className = "";
    item.innerHTML = navIconSvg(name) + '<span>' + label + '</span>';
    item.addEventListener("click", function () { navigate(name); });
    nav.appendChild(item);
    var page = el("section", "page"); page.id = "page-" + name;
    var head = el("div", "fl-page-head");
    var copy = el("div");
    copy.append(el("div", "fl-eyebrow", eyebrow), el("h1", "", label), el("div", "fl-sub", description));
    head.appendChild(copy);
    page.appendChild(head);
    main.appendChild(page);
    return page;
  }
  function safeText(value) { return String(value === null || value === undefined ? "" : value); }

  async function loadRegistry() {
    var data = await api("/api/lab/registry");
    state.models = data.models || [];
    renderRegistryList();
    return state.models;
  }
  function renderRegistryList() {
    var target = $("#flModelList"); if (!target) return;
    target.replaceChildren();
    var query = ($("#flModelSearch") && $("#flModelSearch").value || "").trim().toLowerCase();
    var items = state.models.filter(function (m) {
      return !query || [m.title,m.model,m.kind,m.status,(m.tags || []).join(" ")].join(" ").toLowerCase().includes(query);
    });
    if (!items.length) { target.appendChild(el("div", "fl-empty", "No matching models. Complete a training run, cache a base model, or change your search.")); return; }
    items.forEach(function (m) {
      var row = el("button", "fl-row" + (state.selectedModel === m.id ? " selected" : ""));
      row.type = "button"; row.style.width = "100%"; row.style.textAlign = "left";
      var mark = el("span", "fl-chip", m.kind === "adapter" ? "Adapter" : m.kind === "export" ? (m.format || "Export") : "Base");
      var copy = el("span", "fl-row-main");
      copy.append(el("strong", "", m.title || m.model || m.id),
        el("small", "", [m.model, m.status, m.created_at, m.adapter_bytes ? formatBytes(m.adapter_bytes) : ""].filter(Boolean).join(" · ")));
      row.append(mark, copy);
      if (m.favorite) row.appendChild(el("span", "fl-chip good", "★"));
      row.addEventListener("click", function () { selectModel(m.id); });
      target.appendChild(row);
    });
  }
  async function selectModel(id) {
    state.selectedModel = id; renderRegistryList();
    var target = $("#flModelDetail"); if (!target) return;
    target.replaceChildren(el("div", "fl-empty", "Loading model details…"));
    try {
      var selected = state.models.find(function (item) { return item.id === id; });
      var pair = await Promise.all([
        api("/api/lab/registry/" + encodeURIComponent(id) + "/card"),
        selected && selected.kind === "adapter" ? api("/api/lab/registry/" + encodeURIComponent(id) + "/checkpoints") : Promise.resolve({ checkpoints: [] })
      ]);
      var details = pair[0], checkpoints = pair[1];
      target.replaceChildren();
      var item = details.entry;
      target.append(el("div", "fl-eyebrow", item.kind.replace("_", " ")),
        el("h2", "", item.title || item.model || id),
        el("div", "fl-muted", item.model + " · " + item.status + " · " + (item.created_at || "No creation date")));
      var fields = el("div", "fl-fields");
      var titleField = el("div", "fl-field"), titleLabel = el("label", "", "Display name"), titleInput = el("input", "fl-input");
      titleInput.value = item.title || ""; titleField.append(titleLabel, titleInput);
      var tagField = el("div", "fl-field"), tagLabel = el("label", "", "Tags · comma-separated"), tagsInput = el("input", "fl-input");
      tagsInput.value = (item.tags || []).join(", "); tagField.append(tagLabel, tagsInput);
      fields.append(titleField, tagField); target.appendChild(fields);
      var noteField = el("div", "fl-field"), noteLabel = el("label", "", "Notes"), notes = el("textarea", "fl-textarea");
      noteLabel.textContent = "Notes"; notes.value = item.notes || ""; noteField.append(noteLabel, notes); target.appendChild(noteField);
      var actions = el("div", "fl-button-row"); actions.style.marginTop = "9px";
      var favorite = button(item.favorite ? "★ Favorited" : "☆ Favorite", async function () {
        await jsonPost("/api/lab/registry/" + encodeURIComponent(id), "PATCH", { favorite: !item.favorite });
        await loadRegistry(); await selectModel(id);
      });
      var save = button("Save details", async function () {
        save.disabled = true;
        try {
          await jsonPost("/api/lab/registry/" + encodeURIComponent(id), "PATCH", {
            title: titleInput.value, tags: tagsInput.value.split(",").map(function (x) { return x.trim(); }).filter(Boolean),
            notes: notes.value
          });
          toast("Model registry updated.", "success"); await loadRegistry(); await selectModel(id);
        } catch (error) { toast(error.message, "error"); }
        finally { save.disabled = false; }
      }, "primary");
      var copy = button("Copy model card", function () {
        var text = details.markdown;
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(function () { toast("Model card copied.", "success"); }).catch(function () { fallbackCopy(text); });
        } else fallbackCopy(text);
      });
      actions.append(favorite, save, copy); target.appendChild(actions);
      var lineage = el("div", "fl-result");
      if (details.lineage && details.lineage.datasets) {
        lineage.appendChild(el("strong", "", "Model lineage"));
        kv(lineage, "Base model", details.lineage.base_model);
        details.lineage.datasets.forEach(function (dataset) { kv(lineage, "Dataset", dataset.name + " · " + (dataset.examples || "?") + " rows"); });
        if (details.lineage.parent_run_id) kv(lineage, "Parent run", details.lineage.parent_run_id);
        Object.keys(details.lineage.training || {}).forEach(function (key) { kv(lineage, key.replace(/_/g, " "), details.lineage.training[key]); });
      } else {
        lineage.appendChild(el("strong", "", "Artifact details"));
        kv(lineage, "Format", item.format || item.source);
        kv(lineage, "Storage", formatBytes(item.size_bytes || item.adapter_bytes || 0));
        kv(lineage, "Destination", item.destination || item.path);
      }
      target.appendChild(lineage);
      if (checkpoints.checkpoints && checkpoints.checkpoints.length) {
        var box = el("div", "fl-result");
        box.appendChild(el("strong", "", "Checkpoint browser · " + checkpoints.checkpoints.length + " files"));
        checkpoints.checkpoints.forEach(function (file) { kv(box, file.name, formatBytes(file.bytes)); });
        target.appendChild(box);
      }
      var cardBox = el("details", "fl-result");
      var summary = el("summary", "", "Generated model card (Markdown)"); summary.style.cursor = "pointer";
      var pre = el("pre", "fl-mono", details.markdown); pre.style.whiteSpace = "pre-wrap"; pre.style.marginTop = "8px";
      cardBox.append(summary, pre); target.appendChild(cardBox);
    } catch (error) {
      target.replaceChildren(el("div", "fl-empty", error.message || "Could not load this model."));
    }
  }
  function fallbackCopy(text) {
    var field = document.createElement("textarea"); field.value = text;
    field.style.position = "fixed"; field.style.opacity = "0"; document.body.appendChild(field);
    field.select();
    try { document.execCommand("copy"); toast("Model card copied.", "success"); }
    catch (_) { toast("Copy is not available in this browser.", "warning"); }
    field.remove();
  }

  async function loadDatasets() {
    var data = await api("/api/datasets");
    state.datasets = data.datasets || [];
    renderDatasetOptions();
    return state.datasets;
  }
  function renderDatasetOptions() {
    ["#flDatasetA","#flDatasetB"].forEach(function (selector) {
      var select = $(selector); if (!select) return;
      var previous = select.value;
      select.replaceChildren();
      state.datasets.forEach(function (dataset) {
        var option = document.createElement("option"); option.value = dataset.id;
        option.textContent = dataset.name + " · " + Number(dataset.examples || 0).toLocaleString() + " rows";
        select.appendChild(option);
      });
      if (state.datasets.some(function (d) { return d.id === previous; })) select.value = previous;
    });
    var list = $("#flMixSources");
    if (list) {
      list.replaceChildren();
      state.datasets.forEach(function (dataset, index) {
        var row = el("div", "fl-row");
        var check = document.createElement("input"); check.type = "checkbox"; check.value = dataset.id; check.checked = index < 2;
        var copy = el("span", "fl-row-main"); copy.append(el("strong", "", dataset.name), el("small", "", dataset.format + " · " + Number(dataset.examples || 0).toLocaleString() + " rows"));
        var weight = el("input", "fl-input"); weight.type = "number"; weight.min = ".1"; weight.max = "100"; weight.step = ".1"; weight.value = "1"; weight.style.width = "70px"; weight.setAttribute("aria-label", "Mixture weight for " + dataset.name);
        row.append(check, copy, weight); row.dataset.datasetId = dataset.id; list.appendChild(row);
      });
    }
  }
  async function analyzeDataset() {
    var id = $("#flDatasetA").value; if (!id) return;
    var target = $("#flProfile"); target.replaceChildren(el("div", "fl-empty", "Analyzing dataset…"));
    try {
      var profile = await api("/api/lab/datasets/" + encodeURIComponent(id) + "/profile");
      target.replaceChildren();
      var top = el("div", "fl-stat-grid");
      stat(top, "Hygiene score", profile.quality_score + "/100", "Heuristic only");
      stat(top, "Examples scanned", Number(profile.scanned_examples).toLocaleString(), profile.sample_limited ? "Sample limited" : "Full dataset");
      stat(top, "Exact duplicates", Number(profile.duplicate_rows).toLocaleString(), "Within scanned rows");
      stat(top, "Short / empty", Number(profile.short_rows + profile.empty_rows).toLocaleString(), "Potentially low-information rows");
      target.appendChild(top);
      target.append(el("div", "fl-muted", profile.quality_method));
      var fields = el("div", "fl-result"); fields.appendChild(el("strong", "", "Field coverage"));
      profile.field_coverage.forEach(function (field) {
        var row = el("div", "fl-kv"); row.append(el("span", "", field.field), el("span", "", field.percent + "% · " + field.rows.toLocaleString() + " rows")); fields.appendChild(row);
      });
      target.appendChild(fields);
    } catch (error) { target.replaceChildren(el("div", "fl-empty", error.message)); }
  }
  async function compareDatasets() {
    var a = $("#flDatasetA").value, b = $("#flDatasetB").value;
    if (!a || !b) return;
    var target = $("#flDiff"); target.replaceChildren(el("div", "fl-empty", "Comparing datasets…"));
    try {
      var data = await api("/api/lab/datasets/diff?a=" + encodeURIComponent(a) + "&b=" + encodeURIComponent(b));
      target.replaceChildren();
      if (!data.compatible) { target.appendChild(el("div", "fl-empty", data.message)); return; }
      var similarity = data.jaccard_similarity_percent;
      target.append(el("strong", "", "Sampled overlap · " + similarity + "%"),
        el("div", "fl-bar")); 
      var bar = $(".fl-bar", target); var fill = el("i"); fill.style.width = similarity + "%"; bar.appendChild(fill);
      target.append(el("div", "fl-muted", data.shared_examples_sampled + " shared exact examples in a sample of " + data.a_sampled + " and " + data.b_sampled + " rows. This is a sample-based overlap estimate."));
    } catch (error) { target.replaceChildren(el("div", "fl-empty", error.message)); }
  }
  async function deduplicateDataset() {
    var id = $("#flDatasetA").value; if (!id) return;
    if (!window.confirm("Create a deduplicated copy? The original dataset will remain unchanged.")) return;
    var b = $("#flDedupe"); b.disabled = true;
    try {
      var result = await jsonPost("/api/lab/datasets/" + encodeURIComponent(id) + "/deduplicate");
      toast("Created a clean copy · removed " + result.removed + " duplicates.", "success");
      await loadDatasets();
      $("#flDatasetA").value = result.dataset.id;
      await analyzeDataset();
    } catch (error) { toast(error.message, "error"); }
    finally { b.disabled = false; }
  }
  async function createMix() {
    var selected = $$("#flMixSources .fl-row").filter(function (row) { return $("input[type=checkbox]", row).checked; });
    if (selected.length < 2) { toast("Choose at least two datasets.", "warning"); return; }
    var body = {
      items: selected.map(function (row) { return { dataset_id: row.dataset.datasetId, weight: Number($("input[type=number]", row).value) || 1 }; }),
      training_mode: $("#flMixMode").value, rows: Number($("#flMixRows").value) || null,
      seed: Number($("#flMixSeed").value) || 42, name: $("#flMixName").value.trim() || "Weighted dataset mix"
    };
    try {
      var result = await jsonPost("/api/lab/datasets/mix", "POST", body);
      toast("Weighted mixture created.", "success");
      await loadDatasets();
      $("#flDatasetA").value = result.dataset.id;
      await analyzeDataset();
    } catch (error) { toast(error.message, "error"); }
  }

  async function loadExperiments() {
    var data = await api("/api/lab/experiments");
    state.experiments = data.experiments || [];
    renderExperiments();
  }
  function renderExperiments() {
    var target = $("#flExperimentList"); if (!target) return;
    target.replaceChildren();
    var items = state.experiments.slice().sort(function (a, b) {
      return String(b.started_at || b.created_at || "").localeCompare(String(a.started_at || a.created_at || ""));
    });
    if (!items.length) { target.appendChild(el("div", "fl-empty", "Your training, evaluation, and export experiments will appear here.")); return; }
    items.forEach(function (job) {
      var row = el("button", "fl-row" + (state.selectedExperiment === job.id ? " selected" : ""));
      row.type = "button"; row.style.textAlign = "left"; row.style.width = "100%";
      var label = job.kind === "training" ? "Train" : job.kind === "evaluation" ? "Evaluate" : "Export";
      var copy = el("span", "fl-row-main");
      copy.append(el("strong", "", (job.model || job.format || label) + " · " + label),
        el("small", "", [job.benchmark, job.training_mode, job.created_at, job.id].filter(Boolean).join(" · ")));
      row.append(el("span", "fl-chip " + (job.status === "completed" ? "good" : job.status === "failed" ? "bad" : ""), job.status || "unknown"), copy);
      row.addEventListener("click", function () { selectExperiment(job.id); });
      target.appendChild(row);
    });
  }
  function selectExperiment(id) {
    state.selectedExperiment = id;
    renderExperiments();
    var job = state.experiments.find(function (item) { return item.id === id; });
    var target = $("#flExperimentDetail"); if (!target || !job) return;
    target.replaceChildren(el("h3", "", job.model || job.format || "Experiment"));
    kv(target, "Type", job.kind); kv(target, "Status", job.status); kv(target, "ID", job.id);
    kv(target, "Created", job.created_at || job.started_at); kv(target, "Duration", job.elapsed_seconds ? Math.round(job.elapsed_seconds) + " sec" : "—");
    if (job.score != null || (job.results && job.results.score != null)) kv(target, "Score", String(job.results && job.results.score != null ? job.results.score : job.score) + "%");
    if (job.loss != null) kv(target, "Latest loss", job.loss);
    var annotate = el("div", "fl-fields"); annotate.style.marginTop = "10px";
    var tagsField = el("div", "fl-field"), tagsLabel = el("label", "", "Tags");
    var tags = el("input", "fl-input"); tags.value = (job.annotation && job.annotation.tags || []).join(", ");
    tagsField.append(tagsLabel, tags);
    var noteField = el("div", "fl-field"), noteLabel = el("label", "", "Experiment notes");
    var notes = el("textarea", "fl-textarea"); notes.value = (job.annotation && job.annotation.notes) || "";
    noteField.append(noteLabel, notes); annotate.append(tagsField, noteField); target.appendChild(annotate);
    target.appendChild(button("Save experiment notes", async function () {
      try {
        var prefix = job.kind === "training" ? "run_" : job.kind === "evaluation" ? "evaluation_" : "export_";
        await jsonPost("/api/lab/experiments/" + prefix + encodeURIComponent(job.id), "PATCH",
          { tags: tags.value.split(",").map(function (x) { return x.trim(); }).filter(Boolean), notes: notes.value });
        toast("Experiment notes saved.", "success"); await loadExperiments(); selectExperiment(id);
      } catch (error) { toast(error.message, "error"); }
    }, "primary"));
    if (job.kind === "training" && job.loss != null) {
      var chart = el("div", "fl-result");
      chart.appendChild(el("strong", "", "Training loss"));
      var points = (job.logs || []).map(function (item) {
        var m = String(item.text || "").match(/(?:loss|train loss)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)/i);
        return m ? Number(m[1]) : null;
      }).filter(function (x) { return x !== null && Number.isFinite(x); }).slice(-50);
      if (points.length > 1) {
        var min = Math.min.apply(Math, points), max = Math.max.apply(Math, points), width = 320, height = 70;
        var svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        svg.setAttribute("viewBox", "0 0 " + width + " " + height); svg.setAttribute("width", "100%"); svg.setAttribute("height", "70");
        var path = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
        var coords = points.map(function (v, i) { return (8 + i * (width - 16) / (points.length - 1)) + "," + (height - 8 - (v - min) / Math.max(.000001, max - min) * (height - 16)); }).join(" ");
        path.setAttribute("points", coords); path.setAttribute("fill", "none"); path.setAttribute("stroke", "#6e936f"); path.setAttribute("stroke-width", "2");
        svg.appendChild(path); chart.appendChild(svg);
      } else chart.appendChild(el("div", "fl-muted", "Loss history is not available in this run's saved logs."));
      kv(chart, "Latest", job.loss); kv(chart, "Validation", job.val_loss);
      target.appendChild(chart);
    }
  }

  function addTrainingUtilities() {
    var page = $("#page-train"); if (!page || $("#flTrainingTools")) return;
    var tools = el("div", "fl-card"); tools.id = "flTrainingTools";
    var head = el("div", "fl-card-head");
    head.append(el("div", "", "Training templates & autosave"), el("span", "fl-chip", "Local settings"));
    var body = el("div", "fl-card-body");
    var bar = el("div", "fl-template-bar");
    var select = el("select", "fl-select"); select.style.width = "230px";
    [
      ["balanced","Balanced LoRA · SFT"],
      ["coding","Coding SFT"],
      ["low_memory","Low-memory CPT"],
      ["full","Full fine-tuning · cautious"]
    ].forEach(function (item) {
      var option = document.createElement("option"); option.value = item[0]; option.textContent = item[1]; select.appendChild(option);
    });
    var apply = button("Apply template", function () { applyTemplate(select.value); }, "primary");
    var undo = button("Undo", function () { restoreSnapshot(undoStack, redoStack); });
    var redo = button("Redo", function () { restoreSnapshot(redoStack, undoStack); });
    bar.append(select, apply, undo, redo);
    body.append(bar, el("div", "fl-muted", "Training settings are autosaved in this browser. Templates are starting points; review memory and model compatibility before training."));
    tools.append(head, body);
    var grid = $(".grid", page);
    if (grid) page.insertBefore(tools, grid); else page.insertBefore(tools, page.children[1] || null);
    setupPreferences();
  }
  function applyTemplate(name) {
    var values = {
      balanced: { fineTuneType:"lora", trainingMode:"sft", iterations:"300", batchSize:"2", learningRate:"0.0001", maxSeqLength:"2048", gradCheckpoint:false },
      coding: { fineTuneType:"lora", trainingMode:"sft", iterations:"500", batchSize:"2", learningRate:"0.00008", maxSeqLength:"4096", gradCheckpoint:true },
      low_memory: { fineTuneType:"lora", trainingMode:"cpt", iterations:"300", batchSize:"1", learningRate:"0.00005", maxSeqLength:"512", gradCheckpoint:true },
      full: { fineTuneType:"full", trainingMode:"sft", iterations:"100", batchSize:"1", learningRate:"0.00001", maxSeqLength:"1024", gradCheckpoint:true }
    }[name];
    if (!values) return;
    var current = snapshotPreferences(); undoStack.push(current); redoStack = []; lastSnapshot = current;
    Object.keys(values).forEach(function (id) {
      var field = document.getElementById(id); if (!field) return;
      if (field.type === "checkbox") field.checked = Boolean(values[id]); else field.value = values[id];
      field.dispatchEvent(new Event("change", { bubbles: true }));
    });
    savePreferences(); lastSnapshot = snapshotPreferences();
    toast("Training template applied. Review settings before starting.", "success");
  }
  function snapshotPreferences() {
    var out = {};
    prefIds.forEach(function (id) {
      var field = document.getElementById(id); if (!field) return;
      out[id] = field.type === "checkbox" ? field.checked : field.multiple ? Array.from(field.selectedOptions).map(function (o) { return o.value; }) : field.value;
    });
    return out;
  }
  function savePreferences() {
    try { localStorage.setItem(PREF_KEY, JSON.stringify(snapshotPreferences())); } catch (_) {}
  }
  function applyPreferences(values) {
    if (!values || typeof values !== "object") return;
    prefIds.forEach(function (id) {
      var field = document.getElementById(id); if (!field || !(id in values)) return;
      if (field.type === "checkbox") field.checked = Boolean(values[id]);
      else if (field.multiple && Array.isArray(values[id])) Array.from(field.options).forEach(function (o) { o.selected = values[id].includes(o.value); });
      else field.value = values[id];
      field.dispatchEvent(new Event("change", { bubbles: true }));
    });
  }
  function setupPreferences() {
    var saved = null;
    try { saved = JSON.parse(localStorage.getItem(PREF_KEY) || "null"); } catch (_) {}
    if (saved) applyPreferences(saved);
    lastSnapshot = snapshotPreferences();
    prefIds.forEach(function (id) {
      var field = document.getElementById(id); if (!field) return;
      field.addEventListener("change", function () {
        var next = snapshotPreferences();
        if (lastSnapshot && JSON.stringify(lastSnapshot) !== JSON.stringify(next)) {
          undoStack.push(lastSnapshot); if (undoStack.length > 30) undoStack.shift(); redoStack = [];
        }
        lastSnapshot = next; savePreferences();
        updateUndoButtons();
      });
    });
    updateUndoButtons();
  }
  function restoreSnapshot(from, to) {
    if (!from.length) return;
    var current = snapshotPreferences();
    to.push(current);
    var prior = from.pop();
    applyPreferences(prior); lastSnapshot = snapshotPreferences(); savePreferences(); updateUndoButtons();
  }
  function updateUndoButtons() {
    var tools = $("#flTrainingTools"); if (!tools) return;
    var buttons = $$(".fl-btn", tools);
    buttons.forEach(function (b) {
      if (b.textContent === "Undo") b.disabled = undoStack.length === 0;
      if (b.textContent === "Redo") b.disabled = redoStack.length === 0;
    });
  }

  function addSearch() {
    var titlebar = $(".titlebar"); if (!titlebar || $("#flSearchOverlay")) return;
    var open = button("Search", openSearch, "fl-search-button");
    open.id = "flSearchTrigger"; open.title = "Search workspace · ⌘⇧F";
    titlebar.appendChild(open);
    var overlay = el("div", "fl-search-overlay"); overlay.id = "flSearchOverlay"; overlay.hidden = true;
    var panel = el("section", "fl-search-panel"); panel.setAttribute("role", "dialog"); panel.setAttribute("aria-modal", "true"); panel.setAttribute("aria-label", "Search Forge");
    var input = el("input", "fl-search-input"); input.placeholder = "Search datasets, models, and experiments…"; input.setAttribute("aria-label", input.placeholder);
    var results = el("div", "fl-search-results"); results.id = "flSearchResults";
    var footer = el("div", "fl-search-footer", "Enter to open · Esc to close · ⌘⇧F");
    panel.append(input, results, footer); overlay.appendChild(panel); document.body.appendChild(overlay);
    input.addEventListener("input", renderSearch);
    input.addEventListener("keydown", function (event) {
      if (event.key === "Escape") closeSearch();
      if (event.key === "Enter") {
        var first = $(".fl-search-result", results);
        if (first) first.click();
      }
    });
    overlay.addEventListener("mousedown", function (event) { if (event.target === overlay) closeSearch(); });
    function renderSearch() {
      var term = input.value.trim().toLowerCase(); results.replaceChildren();
      var found = [];
      state.models.forEach(function (item) { if ((item.title + " " + item.model + " " + item.kind).toLowerCase().includes(term)) found.push({ title:item.title || item.model, detail:"Model · " + item.status, page:"models", id:item.id }); });
      state.datasets.forEach(function (item) { if ((item.name + " " + item.format + " " + item.id).toLowerCase().includes(term)) found.push({ title:item.name, detail:"Dataset · " + item.examples + " rows", page:"data-lab", id:item.id }); });
      state.experiments.forEach(function (item) { if ((item.model + " " + item.id + " " + item.benchmark + " " + item.kind).toLowerCase().includes(term)) found.push({ title:item.model || item.id, detail:"Experiment · " + item.kind + " · " + item.status, page:"experiments", id:item.id }); });
      if (!term) found = found.slice(0, 15);
      if (!found.length) { results.appendChild(el("div", "fl-empty", term ? "No matches." : "Type to search your Forge workspace.")); return; }
      found.slice(0, 30).forEach(function (item) {
        var row = el("button", "fl-search-result");
        row.append(el("span", "", item.title), el("small", "", item.detail));
        row.addEventListener("click", function () {
          closeSearch(); navigate(item.page);
          if (item.page === "models") selectModel(item.id);
          if (item.page === "data-lab" && $("#flDatasetA")) { $("#flDatasetA").value = item.id; analyzeDataset(); }
          if (item.page === "experiments") selectExperiment(item.id);
        });
        results.appendChild(row);
      });
    }
    function openSearch() {
      overlay.hidden = false;
      if (!state.models.length) loadRegistry().catch(function () {});
      if (!state.datasets.length) loadDatasets().catch(function () {});
      if (!state.experiments.length) loadExperiments().catch(function () {});
      input.value = ""; renderSearch(); input.focus();
    }
    function closeSearch() { overlay.hidden = true; open.focus(); }
    document.addEventListener("keydown", function (event) {
      if ((event.metaKey || event.ctrlKey) && event.shiftKey && event.key.toLowerCase() === "f") { event.preventDefault(); openSearch(); }
      if (event.key === "Escape" && !overlay.hidden) closeSearch();
    });
    window.forgeOpenSearch = openSearch;
  }

  function buildModelsPage() {
    var page = addPage("models", "Model Registry", "Forge Lab · model management", "A single catalog for base models, trained adapters, exports, versions, checkpoints, and lineage.");
    if (!page || page.dataset.flBuilt) return; page.dataset.flBuilt = "1";
    var stats = el("div", "fl-stat-grid"); stats.id = "flModelStats"; page.appendChild(stats);
    var grid = el("div", "fl-grid");
    var list = card(grid, "Registered models", "Filter by name, type, status, or tag");
    var search = el("input", "fl-input"); search.id = "flModelSearch"; search.placeholder = "Search model registry…";
    search.addEventListener("input", renderRegistryList);
    list.appendChild(search);
    var listTarget = el("div", "fl-list"); listTarget.id = "flModelList"; listTarget.style.marginTop = "9px"; list.appendChild(listTarget);
    var detail = card(grid, "Model details", "Lineage, checkpoints, annotations, and model card");
    detail.id = "flModelDetail"; detail.appendChild(el("div", "fl-empty", "Select a model to inspect its metadata and lineage."));
    page.appendChild(grid);
    page._refresh = async function () {
      try {
        var data = await api("/api/lab/registry");
        state.models = data.models || [];
        stats.replaceChildren();
        stat(stats, "Registry entries", data.count, "Base, adapters, and exports");
        stat(stats, "Adapters", data.adapter_count, "Training run versions");
        stat(stats, "Exports", data.export_count, "Saved model artifacts");
        stat(stats, "Favorites", state.models.filter(function (m) { return m.favorite; }).length, "Starred entries");
        renderRegistryList();
        if (state.selectedModel) selectModel(state.selectedModel);
      } catch (error) { listTarget.replaceChildren(el("div", "fl-empty", error.message)); }
    };
  }
  function buildDataPage() {
    var page = addPage("data-lab", "Dataset Lab", "Forge Lab · data quality", "Profile training data, identify overlap, remove exact duplicates safely, and construct weighted dataset mixtures.");
    if (!page || page.dataset.flBuilt) return; page.dataset.flBuilt = "1";
    var grid = el("div", "fl-grid");
    var profile = card(grid, "Dataset profiler", "Heuristic hygiene checks and field coverage");
    var fields = el("div", "fl-fields");
    var a = el("select", "fl-select"); a.id = "flDatasetA";
    var b = el("select", "fl-select"); b.id = "flDatasetB";
    var fa = el("div", "fl-field"), fb = el("div", "fl-field");
    fa.append(el("label", "", "Primary dataset"), a); fb.append(el("label", "", "Compare with"), b);
    fields.append(fa, fb); profile.appendChild(fields);
    var actions = el("div", "fl-button-row");
    actions.append(button("Analyze", analyzeDataset, "primary"), button("Compare overlap", compareDatasets));
    var dedupeButton = button("Create deduplicated copy", deduplicateDataset);
    dedupeButton.id = "flDedupe"; actions.appendChild(dedupeButton);
    profile.appendChild(actions);
    var profileResult = el("div"); profileResult.id = "flProfile"; profileResult.style.marginTop = "10px"; profileResult.appendChild(el("div", "fl-empty", "Select a dataset and run the profiler."));
    profile.appendChild(profileResult);
    var diff = card(grid, "Dataset comparison", "Sampled exact overlap");
    var diffResult = el("div"); diffResult.id = "flDiff"; diffResult.appendChild(el("div", "fl-empty", "Compare two datasets to estimate exact example overlap."));
    diff.appendChild(diffResult);
    page.appendChild(grid);
    var mix = card(page, "Weighted dataset mixer", "Creates a new dataset; original uploads remain unchanged");
    var mixList = el("div", "fl-list"); mixList.id = "flMixSources"; mix.appendChild(mixList);
    var mixFields = el("div", "fl-fields"); mixFields.style.marginTop = "10px";
    var name = el("input", "fl-input"); name.id = "flMixName"; name.value = "Weighted dataset mix";
    var rows = el("input", "fl-input"); rows.id = "flMixRows"; rows.type = "number"; rows.min = "1"; rows.max = "200000"; rows.placeholder = "Total rows · blank = sum";
    var seed = el("input", "fl-input"); seed.id = "flMixSeed"; seed.type = "number"; seed.value = "42";
    var mode = el("select", "fl-select"); mode.id = "flMixMode";
    [["sft","SFT · same schema"],["cpt","CPT · convert all rows to text"]].forEach(function (pair) { var o=document.createElement("option");o.value=pair[0];o.textContent=pair[1];mode.appendChild(o); });
    [[name,"Mixture name"],[rows,"Output rows · max 200,000"],[seed,"Deterministic seed"],[mode,"Training mode"]].forEach(function (pair) { var f=el("div","fl-field");f.append(el("label","",pair[1]),pair[0]);mixFields.appendChild(f); });
    mix.appendChild(mixFields);
    mix.appendChild(button("Create weighted mixture", createMix, "primary"));
    mix.appendChild(el("div", "fl-muted", "Weights control how often each source is selected. When a source reaches its end, it cycles from the beginning, so a high-weight small dataset can be repeated."));
    page._refresh = loadDatasets;
  }
  function buildExperimentsPage() {
    var page = addPage("experiments", "Experiments", "Forge Lab · experiment tracking", "Keep run notes, inspect training history, compare benchmark results, and build a model leaderboard.");
    if (!page || page.dataset.flBuilt) return; page.dataset.flBuilt = "1";
    var stats = el("div", "fl-stat-grid"); stats.id = "flExperimentStats"; page.appendChild(stats);
    var grid = el("div", "fl-grid");
    var list = card(grid, "Experiment history", "Training, evaluation, and export records");
    var listTarget = el("div", "fl-list"); listTarget.id = "flExperimentList"; list.appendChild(listTarget);
    var detail = card(grid, "Experiment details", "Reproducibility notes and training curve");
    detail.id = "flExperimentDetail"; detail.appendChild(el("div", "fl-empty", "Select an experiment to inspect and annotate it."));
    page.appendChild(grid);
    var board = card(page, "Evaluation leaderboard", "Completed benchmark scores, grouped by benchmark");
    var controls = el("div", "fl-fields");
    var select = el("select", "fl-select"); select.id = "flLeaderboardFilter";
    var all = document.createElement("option"); all.value = ""; all.textContent = "All benchmarks"; select.appendChild(all);
    controls.appendChild((function(){var f=el("div","fl-field");f.append(el("label","","Filter benchmark"),select);return f;})());
    board.appendChild(controls);
    var table = el("div"); table.id = "flLeaderboard"; table.appendChild(el("div", "fl-empty", "Loading scores…")); board.appendChild(table);
    select.addEventListener("change", loadLeaderboard);
    page._refresh = async function () {
      try {
        var data = await api("/api/lab/experiments");
        state.experiments = data.experiments || [];
        stats.replaceChildren();
        stat(stats,"Experiments",state.experiments.length,"Saved jobs");
        stat(stats,"Training runs",state.experiments.filter(function(x){return x.kind==="training";}).length,"All statuses");
        stat(stats,"Evaluations",state.experiments.filter(function(x){return x.kind==="evaluation"&&x.status==="completed";}).length,"Completed runs");
        stat(stats,"Failures",state.experiments.filter(function(x){return x.status==="failed";}).length,"Review errors");
        renderExperiments();
        if (state.selectedExperiment) selectExperiment(state.selectedExperiment);
        await loadLeaderboard();
      } catch (error) { listTarget.replaceChildren(el("div", "fl-empty", error.message)); }
    };
  }
  function buildMoEBuilderPage() {
    var page = addPage("moe-builder", "MoE Builder", "Forge Lab · architecture conversion",
      "Choose a Hugging Face model or a successful local training run. Forge downloads or merges the source, builds the MoE, then exposes benchmark and export actions.");
    if (!page || page.dataset.flBuilt) return;
    page.dataset.flBuilt = "1";

    var grid = el("div", "fl-grid");
    var sourceCard = card(grid, "Source", "Start from a model repository, a local checkpoint, or a successful local training run");
    var sourceType = el("select", "fl-select");
    [["base_model","Hugging Face / local model"],["training_run","Successful training run"]].forEach(function (pair) {
      var option = document.createElement("option"); option.value = pair[0]; option.textContent = pair[1]; sourceType.appendChild(option);
    });
    var sourceField = el("div", "fl-field");
    sourceField.append(el("label", "", "Source type"), sourceType);
    var model = el("input", "fl-input");
    model.id = "flMoeModel";
    model.placeholder = "account/model-name or local checkpoint folder";
    var modelList = document.createElement("datalist"); modelList.id = "flMoeCachedModels"; model.setAttribute("list", modelList.id);
    var modelField = el("div", "fl-field");
    modelField.append(el("label", "", "Hugging Face model ID / local path"), model, modelList);
    var trainingRun = el("select", "fl-select"); trainingRun.id = "flMoeTrainingRun";
    var runField = el("div", "fl-field");
    runField.append(el("label", "", "Completed local training run"), trainingRun);
    sourceCard.append(sourceField, modelField, runField);
    var refreshSources = button("Refresh sources", loadSources, ""); sourceCard.appendChild(refreshSources);

    var settings = card(grid, "Expert topology", "Choose the expert count and initialization strategy");
    var fields = el("div", "fl-fields");
    var experts = el("select", "fl-select"); experts.id = "flMoeExperts";
    [[4,"4 experts"],[8,"8 experts"],[16,"16 experts"]].forEach(function (pair) {
      var option = document.createElement("option"); option.value = String(pair[0]); option.textContent = pair[1];
      if (pair[0] === 8) option.selected = true; experts.appendChild(option);
    });
    var topK = el("select", "fl-select"); topK.id = "flMoeTopK";
    [[1,"Top-1"],[2,"Top-2"],[4,"Top-4"]].forEach(function (pair) {
      var option = document.createElement("option"); option.value = String(pair[0]); option.textContent = pair[1];
      if (pair[0] === 2) option.selected = true; topK.appendChild(option);
    });
    var strategy = el("select", "fl-select"); strategy.id = "flMoeStrategy";
    [["split","Partition FFN neurons · smaller"],["replicate","Replicate full FFN · larger"]].forEach(function (pair) {
      var option = document.createElement("option"); option.value = pair[0]; option.textContent = pair[1]; strategy.appendChild(option);
    });
    var output = el("input", "fl-input"); output.id = "flMoeOutput"; output.value = "moe-model"; output.maxLength = 80;
    [[experts,"Total experts"],[topK,"Experts active per token"],[strategy,"Initialization strategy"],[output,"Output model name"]].forEach(function (pair) {
      var field = el("div", "fl-field"); field.append(el("label", "", pair[1]), pair[0]); fields.appendChild(field);
    });
    settings.appendChild(fields);

    var actions = el("div", "fl-button-row");
    var startButton = button("Start MoE build", start, "primary");
    actions.appendChild(startButton); settings.appendChild(actions);
    settings.appendChild(el("div", "fl-muted",
      "Start handles the source automatically: it downloads a compatible model when needed, or merges the selected completed local MLX adapter before conversion. Only standard text-only Llama, Mistral, and guarded Qwen2 checkpoints are currently supported. Muse Glimmer 1.5 is detected and stopped before its full checkpoint is downloaded."));
    var resultCard = card(page, "Build progress", "Download, optional adapter merge, architecture check, and conversion");
    var result = el("div"); result.id = "flMoeResult";
    result.appendChild(el("div", "fl-empty", "Choose a source and press Start MoE build."));
    resultCard.appendChild(result);

    var sourceState = { trainingRuns: [], cachedModels: [] };
    var activeJobId = null;
    var polling = false;
    var benchmarkOptions = null;

    function syncSourceFields() {
      var isRun = sourceType.value === "training_run";
      modelField.style.display = isRun ? "none" : "grid";
      runField.style.display = isRun ? "grid" : "none";
    }
    sourceType.addEventListener("change", syncSourceFields);
    experts.addEventListener("change", function () {
      if (Number(topK.value) >= Number(experts.value)) topK.value = "2";
    });
    function loadSources() {
      refreshSources.disabled = true; refreshSources.textContent = "Refreshing…";
      return api("/api/lab/moe-builder/sources").then(function (data) {
        sourceState.trainingRuns = data.training_runs || [];
        sourceState.cachedModels = data.cached_models || [];
        trainingRun.replaceChildren();
        if (!sourceState.trainingRuns.length) {
          var empty = document.createElement("option"); empty.value = ""; empty.textContent = "No completed local MLX runs available"; trainingRun.appendChild(empty);
        } else {
          sourceState.trainingRuns.forEach(function (item) {
            var option = document.createElement("option"); option.value = item.id;
            option.textContent = (item.model || "Unknown model") + " · " + (item.fine_tune_type || "adapter") + " · " + item.id;
            trainingRun.appendChild(option);
          });
        }
        modelList.replaceChildren();
        sourceState.cachedModels.forEach(function (item) {
          var option = document.createElement("option"); option.value = item.id; option.label = item.name || item.id; modelList.appendChild(option);
        });
      }).catch(function (error) {
        toast("Could not load MoE sources: " + error.message, "warning");
      }).finally(function () {
        refreshSources.disabled = false; refreshSources.textContent = "Refresh sources";
      });
    }
    function renderInspection(job) {
      var inspection = job.inspection || {};
      var estimates = job.estimates || {};
      var result = el("div", "fl-list");
      kv(result, "Architecture", inspection.model_type);
      kv(result, "Layers", inspection.num_hidden_layers);
      kv(result, "Hidden size", inspection.hidden_size);
      kv(result, "Dense FFN width", inspection.intermediate_size);
      kv(result, "Checkpoint size", inspection.weight_bytes ? formatBytes(inspection.weight_bytes) : "—");
      kv(result, "Estimated total parameters", estimates.estimated_total_parameters ? (estimates.estimated_total_parameters / 1e9).toFixed(2) + "B" : "—");
      kv(result, "Estimated active parameters", estimates.estimated_active_parameters ? (estimates.estimated_active_parameters / 1e9).toFixed(2) + "B" : "—");
      kv(result, "Output tensor size", job.result && job.result.total_tensor_bytes ? formatBytes(job.result.total_tensor_bytes) : "—");
      return result;
    }
    async function loadBenchmarks() {
      if (benchmarkOptions) return benchmarkOptions;
      var data = await api("/api/benchmarks");
      benchmarkOptions = data.benchmarks || [];
      return benchmarkOptions;
    }
    function pollExternal(id, label, node) {
      async function tick() {
        try {
          var job = await api("/api/jobs/" + encodeURIComponent(id));
          node.textContent = label + ": " + (job.status || "queued") + (job.progress !== undefined ? " · " + Number(job.progress || 0) + "%" : "") + (job.current_stage ? " · " + job.current_stage : "");
          if (job.status !== "completed" && job.status !== "failed" && job.status !== "canceled") window.setTimeout(tick, 2200);
          else if (job.status === "failed") node.textContent += " · " + (job.error || "See job logs.");
        } catch (error) { node.textContent = label + ": status unavailable (" + error.message + ")"; }
      }
      tick();
    }
    function addPostBuildActions(job) {
      var panel = el("div", "fl-result");
      panel.appendChild(el("strong", "", "Next: benchmark or export this MoE checkpoint"));
      panel.appendChild(el("div", "fl-muted", "The conversion initializes experts and a router; it does not train expert specialization. Benchmark results measure this initialization until you train the MoE."));
      var benchField = el("div", "fl-field");
      var benchSelect = el("select", "fl-select");
      benchField.append(el("label", "", "Benchmark"), benchSelect);
      var benchStatus = el("div", "fl-muted");
      var benchButton = button("Benchmark MoE", async function () {
        benchButton.disabled = true; benchStatus.textContent = "Queueing benchmark…";
        try {
          var response = await jsonPost("/api/evaluations", "POST", {
            benchmark: benchSelect.value, model: job.output_path, runtime: "mlx", max_samples: 100
          });
          if (response.id) { benchStatus.textContent = "Benchmark queued · " + response.id; pollExternal(response.id, "Benchmark", benchStatus); }
          else { benchStatus.textContent = response.message || JSON.stringify(response); }
        } catch (error) { benchStatus.textContent = error.message; }
        finally { benchButton.disabled = false; }
      }, "primary");
      loadBenchmarks().then(function (items) {
        benchSelect.replaceChildren();
        items.forEach(function (item) {
          var option = document.createElement("option"); option.value = item.id; option.textContent = item.name + " · " + item.metric; benchSelect.appendChild(option);
        });
        if (!items.length) { var option = document.createElement("option"); option.value = ""; option.textContent = "No benchmarks available"; benchSelect.appendChild(option); benchButton.disabled = true; }
      }).catch(function (error) { benchStatus.textContent = "Could not load benchmarks: " + error.message; benchButton.disabled = true; });
      panel.append(benchField, benchButton, benchStatus);

      var exportField = el("div", "fl-field");
      var exportSelect = el("select", "fl-select");
      [["mlx","MLX checkpoint"],["gguf","GGUF"],["ternary","Forge Ternary"],["ternary_mlx","Ternary + MLX"],["huggingface","Hugging Face Hub"]].forEach(function (pair) {
        var option = document.createElement("option"); option.value = pair[0]; option.textContent = pair[1]; exportSelect.appendChild(option);
      });
      exportField.append(el("label", "", "Export format"), exportSelect);
      var repoId = el("input", "fl-input"); repoId.placeholder = "account/model-name";
      var repoField = el("div", "fl-field"); repoField.append(el("label", "", "Hugging Face destination (Hub export only)"), repoId); repoField.style.display = "none";
      exportSelect.addEventListener("change", function () { repoField.style.display = exportSelect.value === "huggingface" ? "grid" : "none"; });
      var exportStatus = el("div", "fl-muted");
      var exportButton = button("Export MoE", async function () {
        if (exportSelect.value === "huggingface" && !repoId.value.trim()) { exportStatus.textContent = "Enter the destination repository as account/model-name."; return; }
        exportButton.disabled = true; exportStatus.textContent = "Queueing export…";
        try {
          var response = await jsonPost("/api/export", "POST", {
            model: job.output_path, source_type: "base_model", format: exportSelect.value,
            output_name: output.value.trim() + "-export",
            repo_id: exportSelect.value === "huggingface" ? repoId.value.trim() : null
          });
          if (response.id) { exportStatus.textContent = "Export queued · " + response.id; pollExternal(response.id, "Export", exportStatus); }
          else { exportStatus.textContent = response.message || JSON.stringify(response); }
        } catch (error) { exportStatus.textContent = error.message; }
        finally { exportButton.disabled = false; }
      }, "primary");
      panel.append(exportField, repoField, exportButton, exportStatus);
      result.appendChild(panel);
    }
    async function poll(jobId) {
      if (polling) return;
      polling = true;
      async function tick() {
        try {
          var data = await api("/api/lab/moe-builder/jobs/" + encodeURIComponent(jobId));
          var job = data.job || {};
          result.replaceChildren();
          result.appendChild(el("div", "fl-chip " + (job.status === "completed" ? "good" : job.status === "failed" ? "bad" : "warn"), job.status || "running"));
          var progress = el("div", "fl-bar"); var fill = el("i");
          fill.style.width = String(Math.max(0, Math.min(100, Number(job.progress) || 0))) + "%";
          progress.appendChild(fill); result.appendChild(progress);
          result.appendChild(el("div", "fl-result", String(job.message || "Building…") + " · " + (Number(job.progress) || 0) + "%"));
          if (job.inspection) result.appendChild(renderInspection(job));
          if (job.status === "completed" && job.result) {
            kv(result, "Output", job.output_path);
            kv(result, "Router", "Initialized · specialization training still required");
            polling = false; activeJobId = null;
            addPostBuildActions(job);
            startButton.disabled = false; startButton.textContent = "Start MoE build";
            return;
          }
          if (job.status === "failed") {
            result.appendChild(el("div", "fl-result", String(job.error || "The MoE build failed.")));
            polling = false; activeJobId = null;
            startButton.disabled = false; startButton.textContent = "Start MoE build";
            return;
          }
          window.setTimeout(tick, 1800);
        } catch (error) {
          result.appendChild(el("div", "fl-result", "Could not refresh build status: " + error.message));
          polling = false; startButton.disabled = false; startButton.textContent = "Start MoE build";
        }
      }
      tick();
    }
    async function start() {
      var total = Number(experts.value), active = Number(topK.value);
      if (active >= total) { toast("Experts active per token must be lower than the total expert count.", "warning"); return; }
      if (sourceType.value === "base_model" && !model.value.trim()) { toast("Enter a model ID or local checkpoint folder.", "warning"); return; }
      if (sourceType.value === "training_run" && !trainingRun.value) { toast("Choose a successful local training run.", "warning"); return; }
      startButton.disabled = true; startButton.textContent = "Starting…";
      result.replaceChildren(el("div", "fl-empty", "Queueing architecture check and source preparation…"));
      try {
        var request = {
          source_type: sourceType.value,
          model: sourceType.value === "base_model" ? model.value.trim() : null,
          training_run_id: sourceType.value === "training_run" ? trainingRun.value : null,
          output_name: output.value.trim(),
          num_experts: total, experts_per_token: active, strategy: strategy.value
        };
        var data = await jsonPost("/api/lab/moe-builder/build", "POST", request);
        var job = data.job || {};
        activeJobId = job.id; polling = false;
        startButton.textContent = "Building…";
        poll(job.id);
      } catch (error) {
        result.replaceChildren(el("div", "fl-result", error.message));
        startButton.disabled = false; startButton.textContent = "Start MoE build";
      }
    }
    syncSourceFields();
    loadSources();
  }
  async function loadLeaderboard() {
    var target = $("#flLeaderboard"); if (!target) return;
    try {
      var filter = $("#flLeaderboardFilter").value;
      var data = await api("/api/lab/leaderboard" + (filter ? "?benchmark=" + encodeURIComponent(filter) : ""));
      var select = $("#flLeaderboardFilter"), previous = select.value;
      var choices = data.benchmarks || [];
      select.replaceChildren();
      var all = document.createElement("option"); all.value = ""; all.textContent = "All benchmarks"; select.appendChild(all);
      choices.forEach(function (key) { var o=document.createElement("option");o.value=key;o.textContent=key;select.appendChild(o); });
      select.value = choices.includes(previous) ? previous : "";
      target.replaceChildren();
      if (!data.entries.length) { target.appendChild(el("div", "fl-empty", "Completed evaluation scores appear here.")); return; }
      var table = el("table", "fl-table");
      var thead = el("thead"), header = el("tr");
      ["Benchmark","Model","Runtime","Score","Correct"].forEach(function (text) { header.appendChild(el("th","",text)); }); thead.appendChild(header);
      var body = el("tbody");
      data.entries.forEach(function (item) {
        var row=el("tr"); [item.benchmark,item.model,item.runtime,Number(item.score).toFixed(2)+"%",(item.correct==null?"—":item.correct+" / "+(item.total||"—"))].forEach(function (value) {row.appendChild(el("td","",value));});body.appendChild(row);
      });
      table.append(thead,body); target.appendChild(table);
    } catch (error) { target.replaceChildren(el("div","fl-empty",error.message)); }
  }
  function init() {
    buildModelsPage(); buildDataPage(); buildExperimentsPage(); buildMoEBuilderPage(); addTrainingUtilities(); addSearch();
    $("#flModelSearch") && $("#flModelSearch").addEventListener("input", renderRegistryList);
    loadRegistry().catch(function (e) { console.warn("Forge registry unavailable:", e.message); });
    loadDatasets().catch(function (e) { console.warn("Forge dataset lab unavailable:", e.message); });
    loadExperiments().catch(function (e) { console.warn("Forge experiment history unavailable:", e.message); });
    var observer = new MutationObserver(function () {
      var active = $(".page.active");
      if (!active) return;
      if (active.id === "page-models" && active._refresh) active._refresh();
      if (active.id === "page-data-lab" && active._refresh) active._refresh();
      if (active.id === "page-experiments" && active._refresh) active._refresh();
    });
    $$(".page").forEach(function (page) { observer.observe(page,{attributes:true,attributeFilter:["class"]}); });
    window.addEventListener("focus", function () {
      if ($("#page-experiments.active")) loadExperiments().catch(function(){});
    });
    window.addEventListener("forge-lab-refresh", function () {
      loadExperiments().catch(function(){});
    });
    window.setInterval(function () {
      if ($("#page-experiments.active")) loadExperiments().catch(function(){});
    }, 6000);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
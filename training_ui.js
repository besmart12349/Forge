/* Forge training workspace: a simpler settings bar, an advanced panel, live monitors, and AutoTrain.
 *
 * This script reorganizes the existing Train and Prepare pages without rewriting them. Every control keeps its
 * original element id, so the existing page logic continues to work. Server text is always inserted with textContent.
 */
(function () {
  "use strict";
  if (window.__forgeTrainUi) return;
  window.__forgeTrainUi = true;

  var POLL_MS = 2000;
  var ACTIVE = { queued: 1, running: 1, paused: 1, canceling: 1 };
  var NS = "http://www.w3.org/2000/svg";
  // Training objective (SFT/CPT) is selected independently from the weight-update method.
  var METHODS = [
    { id: "lora", label: "LoRa", color: "#16a34a", ft: "lora", text: "Small adapter layers on a base model. Fast, balanced default." },
    { id: "dora", label: "DoRa", color: "#7c3aed", ft: "dora", text: "Weight-decomposed LoRA for higher adaptation quality." },
    { id: "qlora", label: "QLoRa", color: "#166534", ft: "lora", text: "LoRA on a 4-bit quantized base model. Lowest memory use." },
    { id: "full", label: "Full Fine Tune", color: "#ca8a04", ft: "full", text: "Updates every weight. Most memory. Forge caps the learning rate." },
    { id: "fmt", label: "FMT (Full Model Training)", color: "#ea580c", ft: "full", text: "Trains a randomly initialised LLM from scratch with CPT. Model selection is optional; Forge uses its default architecture and tokenizer blueprint when blank." },
    { id: "cpt", label: "CPT (Continued Pretraining)", color: "#dc2626", ft: "lora", text: "Raw-text full-sequence training to absorb domain knowledge." },
    { id: "mic", label: "MIC · from scratch", color: "#236f78", ft: "full", text: "Mass Information Cluster Training. Uses the Zeither Kernel as an architecture/tokenizer blueprint only, randomly initializes every weight, clusters a large uploaded corpus, and trains all weights with CPT." }
  ];
  var METHOD_BY_ID = {};
  METHODS.forEach(function (m) { METHOD_BY_ID[m.id] = m; });
  var STATUS_COLOR = { queued: "#8a8f98", running: "#2f6fdb", paused: "#d6a100", canceling: "#d6a100", completed: "#1f9d62", failed: "#d6453d", canceled: "#8a8f98" };
  var BENCH_DEFAULT = ["arc_challenge", "mmlu"];

  var $ = function (id) { return document.getElementById(id); };

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }
  function svgEl(tag, attrs) {
    var node = document.createElementNS(NS, tag);
    Object.keys(attrs || {}).forEach(function (key) { node.setAttribute(key, String(attrs[key])); });
    return node;
  }
  function num(value, digits) {
    if (value === null || value === undefined || value === "" || isNaN(Number(value))) return "—";
    return Number(value).toFixed(digits === undefined ? 3 : digits);
  }
  function fmtCount(n) {
    return Number.isInteger(n) ? n.toLocaleString("en-US") : null;
  }
  function paramCountText(job) {
    var total = fmtCount(job.total_parameters);
    if (total) {
      var base = fmtCount(job.base_parameters), adapter = fmtCount(job.adapter_parameters);
      if (job.fine_tune_type === "full" && base) return "Model parameters: " + total + " · full fine-tune · base " + base;
      if (base && adapter) return "Model parameters: " + total + " · base " + base + " + adapter " + adapter;
      return "Model parameters: " + total;
    }
    if (job.status === "completed" && job.parameter_count_error) return "Parameter count unavailable: " + job.parameter_count_error;
    return "";
  }
  function duration(seconds) {
    if (seconds === null || seconds === undefined || !isFinite(seconds) || seconds < 0) return "—";
    var s = Math.round(seconds);
    var h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    if (h) return h + "h " + String(m).padStart(2, "0") + "m";
    if (m) return m + "m " + String(r).padStart(2, "0") + "s";
    return r + "s";
  }
  function gb(bytes) {
    if (bytes === null || bytes === undefined || bytes === "" || isNaN(Number(bytes))) return null;
    return Number(bytes) / (1024 * 1024 * 1024);
  }
  function errorText(detail) {
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map(function (item) { return item && item.msg ? item.msg : ""; }).filter(Boolean).join(" ");
    return "Request failed.";
  }
  function api(path, options) {
    var init = Object.assign({ headers: { Accept: "application/json" } }, options || {});
    return fetch(path, init).then(function (res) {
      return res.json().catch(function () { return null; }).then(function (data) {
        if (!res.ok) {
          var err = new Error((data && errorText(data.detail)) || ("Request failed (" + res.status + ")."));
          err.status = res.status;
          err.data = data;
          throw err;
        }
        return data;
      });
    });
  }
  function store(key, value) {
    try { if (value === null) localStorage.removeItem(key); else localStorage.setItem(key, value); } catch (_) { /* storage is optional */ }
  }
  function read(key) {
    try { return localStorage.getItem(key); } catch (_) { return null; }
  }

  // ---- Method picker -----------------------------------------------------------

  var chosen = null;

  function currentMethodId() {
    if (window.forgeSelectedTrainMethod && METHOD_BY_ID[window.forgeSelectedTrainMethod]) {
      return window.forgeSelectedTrainMethod;
    }
    var ft = $("fineTuneType").value;
    if (chosen) {
      var pick = METHOD_BY_ID[chosen];
      if (pick && pick.ft === ft) return chosen;
    }
    if (ft === "full") return "full";
    if (ft === "dora") return "dora";
    return /4bit/i.test($("trainModel").value || "") ? "qlora" : "lora";
  }

  function applyMethod(id) {
    var m = METHOD_BY_ID[id];
    if (!m) return;
    chosen = id;
    window.forgeSelectedTrainMethod = id;
    var ft = $("fineTuneType");
    if (ft.value !== m.ft) { ft.value = m.ft; ft.dispatchEvent(new Event("change")); }
    if (m.id === "fmt" || m.id === "mic") {
      var objective = $("trainingMode");
      if (objective.value !== "cpt") { objective.value = "cpt"; objective.dispatchEvent(new Event("change")); }
      var fmtLr = $("learningRate");
      fmtLr.value = "0.0003";
      fmtLr.dispatchEvent(new Event("input"));
    }
    if (m.id === "full") {
      var lr = $("learningRate");
      if (Number(lr.value) > 0.00005) { lr.value = "0.00002"; lr.dispatchEvent(new Event("input")); }
    }
    syncPicker();
  }

  var picker = null;

  function buildPicker() {
    var wrap = el("div", "field method-field");
    var label = el("label", "", "Method");
    label.id = "methodLabel";
    var button = el("button", "method-btn");
    button.type = "button";
    button.setAttribute("aria-haspopup", "listbox");
    button.setAttribute("aria-expanded", "false");
    button.setAttribute("aria-labelledby", "methodLabel");
    var dot = el("i", "dot");
    var name = el("span", "m-name");
    var caret = el("span", "caret", "▾");
    caret.setAttribute("aria-hidden", "true");
    button.append(dot, name, caret);
    var list = el("ul", "method-list");
    list.setAttribute("role", "listbox");
    list.setAttribute("aria-labelledby", "methodLabel");
    list.hidden = true;
    // MIC remains registered in METHOD_BY_ID for backend compatibility, but is hidden from the user-facing selector while data is collected.
    METHODS.filter(function (m) { return m.id !== "mic"; }).forEach(function (m) {
      var item = el("li", "method-opt");
      item.setAttribute("role", "option");
      item.setAttribute("aria-selected", "false");
      item.tabIndex = -1;
      item.dataset.id = m.id;
      var swatch = el("i", "dot");
      swatch.style.background = m.color;
      item.append(swatch, el("b", "", m.label), el("small", "", m.text));
      list.append(item);
    });
    var hint = el("div", "method-hint");
    hint.id = "methodHint";
    hint.setAttribute("aria-live", "polite");
    wrap.append(label, button, list, hint);

    function open(focusSelected) {
      list.hidden = false;
      button.setAttribute("aria-expanded", "true");
      if (focusSelected) {
        var current = list.querySelector('[data-id="' + currentMethodId() + '"]');
        if (current) current.focus();
      }
    }
    function close(returnFocus) {
      list.hidden = true;
      button.setAttribute("aria-expanded", "false");
      if (returnFocus) button.focus();
    }
    button.addEventListener("click", function () { if (list.hidden) open(true); else close(false); });
    button.addEventListener("keydown", function (event) {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") { event.preventDefault(); open(true); }
    });
    list.addEventListener("click", function (event) {
      var item = event.target.closest(".method-opt");
      if (!item) return;
      applyMethod(item.dataset.id);
      close(true);
    });
    list.addEventListener("keydown", function (event) {
      var items = Array.prototype.slice.call(list.querySelectorAll(".method-opt"));
      var index = items.indexOf(document.activeElement);
      if (event.key === "ArrowDown") { event.preventDefault(); items[(index + 1) % items.length].focus(); }
      else if (event.key === "ArrowUp") { event.preventDefault(); items[(index - 1 + items.length) % items.length].focus(); }
      else if (event.key === "Enter" || event.key === " ") { event.preventDefault(); if (index >= 0) { applyMethod(items[index].dataset.id); close(true); } }
      else if (event.key === "Escape") { event.preventDefault(); close(true); }
      else if (event.key === "Tab") { close(false); }
    });
    document.addEventListener("click", function (event) {
      if (!list.hidden && !wrap.contains(event.target)) close(false);
    });
    picker = { wrap: wrap, button: button, list: list, hint: hint };
    return wrap;
  }

  function syncPicker() {
    if (!picker) return;
    var id = currentMethodId();
    var m = METHOD_BY_ID[id];
    picker.button.querySelector(".dot").style.background = m.color;
    picker.button.querySelector(".m-name").textContent = m.label;
    picker.list.querySelectorAll(".method-opt").forEach(function (item) {
      var selected = item.dataset.id === id;
      item.setAttribute("aria-selected", selected ? "true" : "false");
      item.style.color = selected ? m.color : "";
    });
    var notes = [m.text];
    var model = $("trainModel").value || "";
    if (id === "qlora" && !/4bit/i.test(model)) notes.push("Your base model name has no 4bit, so pick a 4-bit model ID to get the memory savings.");
    if (id === "full") notes.push("Learning rate is capped at 0.00005 for full fine-tuning.");
    if (id === "fmt") notes.push("Model selection is optional; any supplied model provides architecture and tokenizer files only. Its weights are never used. Trains raw text with CPT, so expect a long run.");
    if (id === "mic") notes.push("Zeither Kernel = architecture/tokenizer blueprint only. MIC initializes all weights randomly, streams uploaded datasets into topical clusters, interleaves the clusters, and trains from scratch with full-weight CPT. Local MLX only.");
    var modelLabel = $("trainModel").closest(".field").querySelector("label");
    if (modelLabel) modelLabel.textContent = id === "mic" ? "Zeither Kernel · architecture + tokenizer only" : id === "fmt" ? "Kernel blueprint (optional)" : "Starting model";
    picker.hint.textContent = notes.join(" ");
  }

  // ---- Page restructure ---------------------------------------------------------

  function restructureTrainPage(page) {
    // Keep the training objective visible beside the optimizer; SFT is not an optimizer.
    var mainIds = ["trainModel", "trainDataset", "trainingMode", "iterations", "learningRate", "batchSize", "computeTarget"];
    var card = $("iterations") && $("iterations").closest(".form-card");
    var oldGrid = page.querySelector(".train-grid");
    var head = page.querySelector(".page-head");
    if (!card || !head) return;

    var bar = el("section", "card train-bar");
    bar.id = "trainBar";
    bar.setAttribute("aria-label", "Training settings");
    var fields = el("div", "bar-fields");
    fields.append(buildPicker());
    mainIds.forEach(function (id) {
      var field = $(id) && $(id).closest(".field");
      if (field) fields.append(field);
    });

    var actions = el("div", "bar-actions");
    var buttons = head.querySelector(".button-row");
    if (buttons) actions.append(buttons);
    var autoChip = el("span", "auto-chip");
    autoChip.id = "autoChip";
    actions.prepend(autoChip);
    bar.append(fields, actions);

    var advanced = el("details", "train-advanced");
    advanced.id = "trainAdvanced";
    var summary = el("summary", "", "Advanced settings");
    summary.append(el("span", "adv-sub", "CPT, context, validation, checkpoints, reasoning, layers, and compute"));
    var advBody = el("div", "adv-body");
    advanced.append(summary, advBody);
    var safety = el("div", "cpt-safety");
    safety.id = "cptSafetyProfile";
    safety.append(el("strong", "", "Mac-safe CPT profile"));
    safety.append(el("p", "", "Applies conservative MLX settings for memory-constrained continued pretraining. Review the values before starting."));
    var applySafe = el("button", "btn", "Apply safe CPT profile");
    applySafe.type = "button";
    var safetyNote = el("div", "cpt-safety-note", "This profile does not guarantee an OOM-free run; actual memory use depends on the model, MLX version, and other running applications.");
    applySafe.addEventListener("click", function () {
      if ($("trainingMode").value !== "cpt") {
        $("trainingMode").value = "cpt";
        $("trainingMode").dispatchEvent(new Event("change"));
      }
      $("fineTuneType").value = "lora";
      $("fineTuneType").dispatchEvent(new Event("change"));
      $("learningRate").value = "0.000005";
      $("batchSize").value = "1";
      $("maxSeqLength").value = "512";
      $("saveEvery").value = "50";
      $("trainSeed").value = "42";
      $("numLayers").value = "8";
      $("gradCheckpoint").checked = true;
      $("validationFraction").value = "0";
      ["learningRate","batchSize","maxSeqLength","saveEvery","trainSeed","numLayers","validationFraction"].forEach(function (id) {
        $(id).dispatchEvent(new Event("input", { bubbles: true }));
        $(id).dispatchEvent(new Event("change", { bubbles: true }));
      });
      $("gradCheckpoint").dispatchEvent(new Event("change", { bubbles: true }));
      safetyNote.textContent = "Applied: LoRA, batch 1, 512-token context, 5e-6 learning rate, 8 trainable layers, gradient checkpointing, and checkpoints every 50 steps.";
    });
    safety.append(applySafe, safetyNote);
    advBody.prepend(safety);
    bar.append(advanced);

    var notes = el("div", "train-notes");
    notes.id = "trainNotes";

    Array.prototype.slice.call(card.children).forEach(function (child) {
      if (child.classList.contains("form-title")) { child.remove(); return; }
      if (child.classList.contains("form-copy")) { advBody.append(child); return; }
      if (child.classList.contains("field")) { advBody.append(child); return; }
      if (child.classList.contains("split")) {
        if (child.children.length) advBody.append(child);
        return;
      }
      notes.append(child);
    });
    card.remove();

    head.after(bar);
    bar.after(notes);

    var monitors = buildMonitors();
    notes.after(monitors);

    var runOutput = el("div", "train-run-output");
    runOutput.id = "trainRunOutput";
    if (oldGrid) {
      Array.prototype.slice.call(oldGrid.querySelectorAll(":scope > .card, :scope > .stack > .card")).forEach(function (cardNode) {
        if (cardNode.classList.contains("monitor")) return;
        runOutput.append(cardNode);
      });
      oldGrid.hidden = true;
    }
    monitors.after(runOutput);
    // Any other original cards on the page (for example Fine-tuned models) join the run output area.
    // The old host monitor is hidden: the new monitors replace it, and its script keeps running harmlessly.
    Array.prototype.slice.call(page.querySelectorAll(".card.monitor")).forEach(function (node) { node.hidden = true; });
    Array.prototype.slice.call(page.querySelectorAll(".card")).forEach(function (node) {
      if (node.closest("#trainBar, #trainMonitors, #trainNotes, #trainRunOutput, .train-grid")) return;
      if (node.classList.contains("monitor")) return;
      runOutput.append(node);
    });

    $("trainModel").addEventListener("input", syncPicker);
    $("fineTuneType").addEventListener("change", syncPicker);
    $("trainingMode").addEventListener("change", syncPicker);
    syncPicker();
  }

  // ---- Charts ------------------------------------------------------------------

  function drawChart(svg, config) {
    svg.replaceChildren();
    var W = 600, H = 220, L = 58, R = 14, T = 12, B = 28;
    var all = [];
    config.series.forEach(function (s) { all = all.concat(s.points); });
    if (!all.length) {
      var empty = svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "axis" });
      empty.textContent = config.empty;
      svg.append(empty);
      return;
    }
    var xs = all.map(function (p) { return p[0]; }), ys = all.map(function (p) { return p[1]; });
    var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs);
    var y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
    if (x1 === x0) x1 = x0 + 1;
    if (config.floorZero) y0 = Math.min(0, y0);
    if (y1 === y0) { y1 = y0 + 1; }
    var pad = (y1 - y0) * 0.08;
    if (!config.floorZero) y0 -= pad;
    y1 += pad;
    if (config.yMax !== undefined && config.yMax !== null && config.yMax > y1) y1 = config.yMax;
    var X = function (x) { return L + (x - x0) / (x1 - x0) * (W - L - R); };
    var Y = function (y) { return T + (1 - (y - y0) / (y1 - y0)) * (H - T - B); };

    var i, value, t;
    for (i = 0; i <= 4; i++) {
      value = y0 + (y1 - y0) * i / 4;
      svg.append(svgEl("line", { x1: L, x2: W - R, y1: Y(value), y2: Y(value), class: "grid" }));
      t = svgEl("text", { x: L - 6, y: Y(value) + 4, "text-anchor": "end", class: "axis" });
      t.textContent = config.yFormat(value);
      svg.append(t);
    }
    for (i = 0; i <= 4; i++) {
      value = x0 + (x1 - x0) * i / 4;
      t = svgEl("text", { x: X(value), y: H - 8, "text-anchor": i === 0 ? "start" : i === 4 ? "end" : "middle", class: "axis" });
      t.textContent = config.xFormat(value);
      svg.append(t);
    }
    config.series.forEach(function (s) {
      if (!s.points.length) return;
      var sorted = s.points.slice().sort(function (a, b) { return a[0] - b[0]; });
      var attrs = {
        points: sorted.map(function (p) { return X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1); }).join(" "),
        fill: "none", stroke: s.color, "stroke-width": 2.2, "stroke-linejoin": "round", "stroke-linecap": "round"
      };
      if (s.dashed) attrs["stroke-dasharray"] = "6 5";
      svg.append(svgEl("polyline", attrs));
      var last = sorted[sorted.length - 1];
      svg.append(svgEl("circle", { cx: X(last[0]), cy: Y(last[1]), r: 3.5, fill: s.color }));
    });
  }

  function chartPanel(title, chartId, valueId, legend) {
    var panel = el("article", "mon-card");
    var head = el("div", "mon-title");
    head.append(el("span", "", title));
    var value = el("b", "mon-value", "—");
    value.id = valueId;
    head.append(value);
    var svg = svgEl("svg", { viewBox: "0 0 600 220", role: "img", "aria-label": title, class: "chart" });
    svg.id = chartId;
    var legendRow = el("div", "mon-legend");
    legend.forEach(function (item) {
      var label = el("span");
      var swatch = el("i");
      swatch.style.borderColor = item.color;
      if (item.dashed) swatch.style.borderTopStyle = "dashed";
      label.append(swatch, document.createTextNode(item.name));
      legendRow.append(label);
    });
    panel.append(head, svg, legendRow);
    return panel;
  }

  function buildMonitors() {
    var section = el("section", "train-monitors");
    section.id = "trainMonitors";
    section.setAttribute("aria-label", "Live training monitors");
    var head = el("div", "mon-head");
    var chip = el("span", "status-chip", "No run");
    chip.id = "uiStatus";
    var meta = el("span", "mon-meta", "Start a run to see live charts.");
    meta.id = "uiRunMeta";
    head.append(chip, meta);

    var grid = el("div", "mon-grid");
    grid.append(
      chartPanel("Training loss", "chartLoss", "valLoss", [{ name: "Training", color: "#2f6fdb" }, { name: "Validation", color: "#e08a1e", dashed: true }]),
      chartPanel("Memory usage", "chartMem", "valMem", [{ name: "Forge process (GB)", color: "#1f9d62" }, { name: "Host memory used (GB)", color: "#8a8f98", dashed: true }]),
      chartPanel("Throughput", "chartTps", "valTps", [{ name: "Tokens per second", color: "#7a4fd1" }])
    );

    var runtime = el("article", "mon-card");
    var rtHead = el("div", "mon-title");
    rtHead.append(el("span", "", "Runtime and ETA"));
    runtime.append(rtHead);
    var tiles = el("div", "tiles");
    [["Elapsed", "tElapsed"], ["Time left (ETA)", "tEta"], ["Step", "tStep"], ["Peak memory", "tPeak"], ["RAM reserve", "tReserve"]].forEach(function (pair) {
      var tile = el("div", "tile");
      tile.append(el("span", "", pair[0]));
      var b = el("b", "", "—");
      b.id = pair[1];
      tile.append(b);
      tiles.append(tile);
    });
    runtime.append(tiles);
    var bar = el("div", "progress");
    bar.setAttribute("role", "progressbar");
    bar.setAttribute("aria-valuemin", "0");
    bar.setAttribute("aria-valuemax", "100");
    bar.setAttribute("aria-valuenow", "0");
    bar.id = "trainingProgressBar";
    var fill = el("i");
    fill.id = "trainingProgressFill";
    bar.append(fill);
    var progressText = el("div", "mon-meta", "");
    progressText.id = "progressText";
    runtime.append(bar, progressText);
    grid.append(runtime);

    var pipeline = el("article", "mon-card mon-wide");
    pipeline.id = "pipelinePanel";
    pipeline.hidden = true;
    var pHead = el("div", "mon-title");
    pHead.append(el("span", "", "AutoTrain pipeline"));
    var stage = el("span", "mon-meta", "");
    stage.id = "pipelineStage";
    pHead.append(stage);
    var table = el("table");
    table.id = "pipelineTable";
    var thead = el("thead");
    var headRow = el("tr");
    ["Benchmark", "Status", "Score", "Items", "Errors / unparsed"].forEach(function (text) { headRow.append(el("th", "", text)); });
    thead.append(headRow);
    table.append(thead, el("tbody"));
    pipeline.append(pHead, table);

    section.append(head, grid, pipeline);
    return section;
  }

  // ---- Live data ---------------------------------------------------------------

  var memory = {};          // run id -> [{ t, proc, host, total }]
  var frozen = {};          // run id -> elapsed seconds when the run stopped
  var benchNames = {};

  function renderChartsFor(job, metrics, nowMs) {
    var points = job.loss_points || [];
    var valPoints = job.val_points || [];
    drawChart($("chartLoss"), {
      series: [
        { color: "#2f6fdb", points: points.filter(function (p) { return p.loss !== null; }).map(function (p) { return [p.step, p.loss]; }) },
        { color: "#e08a1e", dashed: true, points: valPoints.filter(function (p) { return p.loss !== null; }).map(function (p) { return [p.step, p.loss]; }) }
      ],
      yFormat: function (v) { return v.toFixed(2); },
      xFormat: function (v) { return Math.round(v).toString(); },
      empty: "Waiting for the first loss value…"
    });
    var lastLoss = points.length ? points[points.length - 1].loss : null;
    $("valLoss").textContent = lastLoss === null ? "—" : lastLoss.toFixed(4);

    var samples = memory[job.id] || [];
    if (metrics) {
      samples.push({ t: nowMs / 1000, proc: gb(metrics.process_memory), host: gb(metrics.host_memory_used), total: gb(metrics.host_memory_total) });
      memory[job.id] = samples.slice(-1800);
      samples = memory[job.id];
    }
    var origin = samples.length ? samples[0].t : 0;
    drawChart($("chartMem"), {
      series: [
        { color: "#1f9d62", points: samples.filter(function (s) { return s.proc !== null; }).map(function (s) { return [s.t - origin, s.proc]; }) },
        { color: "#8a8f98", dashed: true, points: samples.filter(function (s) { return s.host !== null; }).map(function (s) { return [s.t - origin, s.host]; }) }
      ],
      yFormat: function (v) { return v.toFixed(1); },
      xFormat: function (v) { return duration(v); },
      floorZero: true,
      empty: "Collecting memory samples…"
    });
    var lastSample = samples.length ? samples[samples.length - 1] : null;
    var memorySummary = [];
    if (lastSample && lastSample.proc !== null) memorySummary.push("Process " + lastSample.proc.toFixed(2) + " GB");
    if (lastSample && lastSample.host !== null) {
      memorySummary.push("Host " + lastSample.host.toFixed(1) + (lastSample.total !== null ? " / " + lastSample.total.toFixed(1) : "") + " GB");
    }
    $("valMem").textContent = memorySummary.length ? memorySummary.join(" · ") : "—";
    $("valMem").title = "Forge process memory and host memory used / total";

    var tps = points.filter(function (p) { return p.tps !== null; }).map(function (p) { return [p.step, p.tps]; });
    drawChart($("chartTps"), {
      series: [{ color: "#7a4fd1", points: tps }],
      yFormat: function (v) { return Math.round(v).toString(); },
      xFormat: function (v) { return Math.round(v).toString(); },
      floorZero: true,
      empty: "Throughput appears after the first reported step."
    });
    $("valTps").textContent = tps.length ? Math.round(tps[tps.length - 1][1]) + " tok/s" : "—";
  }

  function renderRuntime(job, nowMs) {
    var points = job.loss_points || [];
    var start = job.started_epoch ? Number(job.started_epoch) : null;
    var active = !!ACTIVE[job.status];
    var lastT = points.length ? points[points.length - 1].t : null;
    var elapsed = null;
    if (start) {
      if (active) elapsed = nowMs / 1000 - start;
      else if (frozen[job.id] !== undefined) elapsed = frozen[job.id];
      else { elapsed = (lastT || nowMs / 1000) - start; frozen[job.id] = elapsed; }
    }
    var recent = points.slice(-40);
    var rate = null;
    if (recent.length >= 2) {
      var a = recent[0], b = recent[recent.length - 1];
      if (b.t > a.t && b.step > a.step) rate = (b.step - a.step) / (b.t - a.t);
    }
    var step = Number(job.step || 0), total = Number(job.iterations || 0);
    var remaining = total - step;
    var eta = null;
    if (job.status === "completed") eta = 0;
    else if (remaining <= 0) eta = 0;
    else if (rate) eta = remaining / rate;

    $("tElapsed").textContent = duration(elapsed);
    $("tEta").textContent = job.status === "completed" ? "Done" : (eta === null ? "Estimating…" : duration(eta));
    $("tStep").textContent = total ? step + " / " + total : String(step);
    $("tPeak").textContent = job.peak_memory || "—";
    $("tReserve").textContent = job.compute_target === "ssh_cuda" ? "Remote" : Number(job.memory_reserve_gb === undefined ? 4 : job.memory_reserve_gb).toFixed(1) + " GB";
    var progress = job.status === "completed" ? 100 : Math.max(0, Math.min(100, Number(job.progress || 0)));
    $("trainingProgressFill").style.width = progress + "%";
    $("trainingProgressBar").setAttribute("aria-valuenow", String(Math.round(progress)));
    var detail = [];
    if (job.learning_rate !== undefined) detail.push("Learning rate " + job.learning_rate);
    if (job.batch_size !== undefined) detail.push("batch " + job.batch_size);
    if (job.memory_profile && job.memory_profile.micro_batch_size !== null && job.memory_profile.micro_batch_size !== undefined) {
      detail.push("auto batch " + job.memory_profile.micro_batch_size);
    }
    if (job.memory_profile && job.memory_profile.max_seq_length) detail.push("auto context " + job.memory_profile.max_seq_length);
    if (job.memory_guard && typeof job.memory_guard.mlx_limit_gb === "number") detail.push("MLX cap " + job.memory_guard.mlx_limit_gb.toFixed(1) + " GB");
    if (job.memory_guard && job.memory_guard.pressure && job.memory_guard.pressure !== "normal") detail.push("RAM pressure " + job.memory_guard.pressure);
    if (job.current_stage) detail.push(job.current_stage);
    $("progressText").textContent = [Math.round(progress) + "%"].concat(detail).join(" · ");
  }

  function renderPipeline(job) {
    var panel = $("pipelinePanel");
    var pipeline = job.autotrain;
    panel.hidden = !pipeline;
    if (!pipeline) return;
    $("pipelineStage").textContent = pipeline.message || "";
    var body = panel.querySelector("tbody");
    body.replaceChildren();
    (pipeline.results || []).forEach(function (row) {
      var tr = el("tr");
      var name = benchNames[row.benchmark] || row.benchmark;
      var score = row.score === undefined || row.score === null ? "—" : row.score.toFixed(1) + "%" + (row.ci95_low !== undefined && row.ci95_low !== null ? " (" + row.ci95_low.toFixed(1) + "–" + row.ci95_high.toFixed(1) + ")" : "");
      var issues = row.error ? row.error : (row.errors !== undefined ? (row.errors || 0) + " / " + (row.unparsed || 0) : "");
      [name, row.status || "queued", score, row.total !== undefined ? String(row.total) : "—", issues].forEach(function (text) { tr.append(el("td", "", text)); });
      body.append(tr);
    });
  }

  function setStatus(job, meta) {
    var chip = $("uiStatus");
    chip.textContent = job ? job.status : "No run";
    var color = job ? (STATUS_COLOR[job.status] || "#8a8f98") : "#8a8f98";
    chip.style.background = color + "26";
    chip.style.color = color;
    $("uiRunMeta").textContent = meta;
  }

  function currentRunId() {
    return read("forge.activeJob");
  }

  var timer = null;
  var busy = false;
  var resetReady = true;
  var observedActiveRuns = {};

  async function tick() {
    if (!resetReady || busy || document.hidden) return;
    busy = true;
    try {
      var list = await api("/api/jobs").catch(function () { return { jobs: [] }; });
      var trainings = (list.jobs || []).filter(function (j) { return j.kind === "training"; });
      var stored = currentRunId();
      var id = null;
      if (stored && trainings.some(function (j) { return j.id === stored; })) id = stored;
      if (!id && trainings.length) {
        trainings.sort(function (a, b) { return String(b.created_at || b.started_at || "").localeCompare(String(a.created_at || a.started_at || "")); });
        id = trainings[0].id;
      }
      if (!id) { setStatus(null, "Start a run to see live charts."); return; }
      var job = await api("/api/jobs/" + encodeURIComponent(id));
      job.id = id;
      if (ACTIVE[job.status] && !observedActiveRuns[id]) {
        observedActiveRuns[id] = true;
        if (typeof window.setForgeTrainTab === "function") window.setForgeTrainTab("monitor");
      }
      var metrics = null;
      if (ACTIVE[job.status]) metrics = await api("/api/metrics?job_id=" + encodeURIComponent(id)).catch(function () { return null; });
      var nowMs = Date.now();
      var metaText = [job.model, job.fine_tune_type, job.training_mode].filter(Boolean).join(" · ") + " · " + id;
      if (job.status === "completed") { var pc = paramCountText(job); if (pc) metaText += " · " + pc; }
      setStatus(job, metaText);
      renderChartsFor(job, metrics, nowMs);
      renderRuntime(job, nowMs);
      renderPipeline(job);
      updateAutoChip();
    } catch (err) {
      setStatus(null, "Forge's server is not reachable right now.");
    } finally {
      busy = false;
    }
  }

  // ---- Start, AutoTrain, and dependency prompts -------------------------------

  function autoSettings() {
    try { return JSON.parse(read("forge.autotrain") || "{}"); } catch (_) { return {}; }
  }
  function autoOn() { return !!autoSettings().on; }

  function updateAutoChip() {
    var chip = $("autoChip");
    var settings = autoSettings();
    var button = $("startTrain");
    if (chip) {
      if (settings.on) {
        var count = (settings.benchmarks || []).length;
        chip.textContent = "AutoTrain on · " + count + " benchmark" + (count === 1 ? "" : "s");
        chip.classList.add("on");
      } else {
        chip.textContent = "AutoTrain off";
        chip.classList.remove("on");
      }
    }
    if (button) {
      var label = settings.on ? "Start AutoTrain " : "Start training run ";
      if (button.firstChild && button.firstChild.nodeType === 3) button.firstChild.textContent = label;
      else button.prepend(document.createTextNode(label));
    }
  }

  function trainBody() {
    var ids = Array.prototype.slice.call($("trainDataset").selectedOptions).map(function (o) { return o.value; }).filter(Boolean);
    return {
      model: $("trainModel").value.trim(),
      dataset_id: ids[0],
      dataset_ids: ids,
      iterations: Number($("iterations").value),
      batch_size: Number($("batchSize").value),
      learning_rate: Number($("learningRate").value),
      fine_tune_type: $("fineTuneType").value,
      training_mode: $("trainingMode").value,
      from_scratch: currentMethodId() === "fmt" || currentMethodId() === "mic",
      training_method: currentMethodId() === "mic" ? "mic" : "standard",
      vision_training_enabled: $("enableVisionTraining").checked,
      max_seq_length: (window.forgeIsMlxVlmSelection && window.forgeIsMlxVlmSelection() && $("computeTarget").value === "local") ? null : ($("maxSeqLength").value ? Number($("maxSeqLength").value) : null),
      save_every: $("saveEvery").value ? Number($("saveEvery").value) : null,
      steps_per_report: Number($("stepsPerReport").value) || 10,
      seed: $("trainSeed").value ? Number($("trainSeed").value) : null,
      num_layers: $("numLayers").value ? Number($("numLayers").value) : null,
      grad_checkpoint: $("gradCheckpoint").checked,
      reasoning_training: $("reasoningTraining").checked,
      reasoning_emphasis: $("reasoningEmphasis").value || "preserve",
      validation_fraction: Number($("validationFraction").value) || 0,
      steps_per_eval: $("stepsPerEval").value ? Number($("stepsPerEval").value) : null,
      resume_run_id: window.resumeRunId || null,
      compute_target: $("computeTarget").value,
      ssh_host: $("sshHost") && $("sshHost").value ? $("sshHost").value.trim() : null,
      remote_directory: $("remoteDirectory") && $("remoteDirectory").value ? $("remoteDirectory").value.trim() : "/workspace/forge"
    };
  }

  function startRun(button) {
    var error = $("trainError") || el("div");
    var train = trainBody();
    if (!train.dataset_ids.length) { error.textContent = "Upload and select a dataset first."; return; }
    if (!train.model && !train.from_scratch) { error.textContent = "Enter a starting model first."; return; }
    if (window.forgeIsMlxVlmSelection && window.forgeIsMlxVlmSelection() && !train.vision_training_enabled) { error.textContent = "Vision training is disabled. Enable Vision training (MLX-VLM) to train on image datasets or vision models."; return; }
    var settings = autoSettings();
    var auto = !!settings.on;
    if (auto && !(settings.benchmarks || []).length) {
      error.textContent = "Choose at least one supported benchmark for AutoTrain.";
      return;
    }
    var url = auto ? "/api/autotrain" : "/api/train";
    var payload = auto ? { train: train, benchmarks: settings.benchmarks || BENCH_DEFAULT, max_samples: settings.samples || 200 } : train;
    error.textContent = "";
    button.disabled = true;
    api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })
      .then(function (result) {
        store("forge.activeJob", result.id);
        window.resumeRunId = null;
        error.textContent = auto ? "AutoTrain started. Training runs first, then each benchmark." : "Training started.";
        if (typeof window.setForgeTrainTab === "function") window.setForgeTrainTab("monitor");
        tick();
      })
      .catch(function (err) {
        if (err.status === 409 && err.data && err.data.needs && window.ForgeDeps && window.ForgeDeps.ensure) {
          error.textContent = err.message;
          window.ForgeDeps.ensure(err.data.feature, {
            title: "Install what training needs",
            onReady: function () { startRun(button); },
            onCancel: function () { error.textContent = "Install the missing dependencies to start this run."; }
          });
        } else {
          error.textContent = err.message || "Could not start the run.";
        }
      })
      .then(function () { button.disabled = false; }, function () { button.disabled = false; });
  }

  // ---- AutoTrain card on the Prepare page -------------------------------------

  function buildAutoTrainCard() {
    var stack = document.querySelector("#page-prepare .stack") || document.querySelector("#page-prepare .prepare-grid");
    if (!stack || $("autoTrainCard")) return;
    var card = el("div", "card form-card");
    card.id = "autoTrainCard";
    card.style.gridColumn = "1 / -1";
    card.append(el("div", "form-title", "AutoTrain"));
    card.append(el("div", "form-copy", "Train, watch the run, then score the new adapter on the benchmarks you pick. Forge runs the steps in order and keeps every score."));
    var toggleLabel = el("label", "switch");
    var toggle = el("input");
    toggle.type = "checkbox";
    toggle.id = "autoTrainOn";
    toggleLabel.append(toggle, el("span", "", " Use AutoTrain for training runs"));
    card.append(toggleLabel);
    var benchField = el("div", "field");
    benchField.append(el("label", "", "Benchmarks to run after training"));
    var list = el("div", "bench-checks");
    list.id = "autoBenchList";
    list.append(el("small", "", "Loading benchmarks…"));
    benchField.append(list);
    card.append(benchField);
    var sampleField = el("div", "field");
    sampleField.append(el("label", "", "Items per benchmark"));
    var samples = el("input", "input");
    samples.id = "autoSamples";
    samples.type = "number";
    samples.min = "10";
    samples.max = "5000";
    sampleField.append(samples);
    card.append(sampleField);
    var note = el("div", "note");
    note.id = "autoNote";
    note.textContent = "AutoTrain runs supported native benchmarks after local MLX training. SWE-bench is not available in AutoTrain.";
    card.append(note);
    stack.append(card);

    var saved = autoSettings();
    toggle.checked = !!saved.on;
    samples.value = String(saved.samples || 200);

    function save() {
      var picked = Array.prototype.slice.call(list.querySelectorAll("input:checked")).map(function (i) { return i.value; });
      var value = { on: toggle.checked, benchmarks: picked, samples: Number(samples.value) || 200 };
      store("forge.autotrain", JSON.stringify(value));
      updateAutoChip();
    }
    toggle.addEventListener("change", save);
    samples.addEventListener("change", save);

    api("/api/benchmarks").then(function (data) {
      benchNames = {};
      list.replaceChildren();
      var available = (data.benchmarks || []).filter(function (bench) { return !String(bench.id || "").startsWith("swebench_"); });
      var availableIds = available.map(function (bench) { return bench.id; });
      var picked = saved.benchmarks && saved.benchmarks.length
        ? saved.benchmarks.filter(function (id) { return availableIds.indexOf(id) !== -1; })
        : BENCH_DEFAULT.filter(function (id) { return availableIds.indexOf(id) !== -1; });
      if (!picked.length) picked = BENCH_DEFAULT.filter(function (id) { return availableIds.indexOf(id) !== -1; });
      available.forEach(function (bench) {
        benchNames[bench.id] = bench.name;
        var label = el("label");
        var box = el("input");
        box.type = "checkbox";
        box.value = bench.id;
        box.checked = picked.indexOf(bench.id) !== -1;
        box.addEventListener("change", save);
        label.append(box, el("span", "", bench.name + (bench.needs_docker ? " (needs Docker)" : "")));
        list.append(label);
      });
      save();
    }).catch(function () {
      list.replaceChildren(el("small", "", "Benchmarks could not be loaded. Check that Forge's server is running."));
    });
  }


  var STYLE = `
#trainBar{display:grid;gap:14px;padding:16px 18px;margin:0 0 14px}
.bar-fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;align-items:start}
#trainDataset{height:88px;min-height:88px}
.bar-fields .field label{line-height:1.45}
.bar-fields .hint{font-size:11px}
.bar-fields .field{margin:0;min-width:0}
.bar-fields .field select,.bar-fields .field input{width:100%;min-width:0}
.bar-actions{display:flex;gap:8px;justify-content:flex-end;align-items:center;flex-wrap:wrap}
.bar-actions .button-row{display:flex;gap:8px;flex-wrap:wrap;margin:0}
.auto-chip{font-size:12px;padding:5px 10px;border-radius:99px;background:var(--soft);color:var(--muted);border:1px solid var(--line);white-space:nowrap}
.auto-chip.on{background:var(--green-bg);color:var(--green);border-color:#cfe3d6}
.method-field{position:relative}
.bench-checks label{display:flex;justify-content:flex-start;align-items:center;gap:8px;text-align:left;margin:0;padding:4px 0;font-size:13px;color:var(--ink);text-transform:none;letter-spacing:0;font-weight:500}.method-btn{width:100%;display:flex;align-items:center;gap:8px;text-align:left;padding:9px 11px;border:1px solid var(--line);border-radius:10px;background:var(--paper);color:var(--ink);font:inherit;cursor:pointer;min-height:40px}
.method-btn .caret{margin-left:auto;color:var(--muted)}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;flex:none}
.method-list{position:absolute;z-index:40;left:0;right:0;top:100%;margin:6px 0 0;padding:6px;list-style:none;border-radius:12px;background:var(--paper);border:1px solid var(--line);box-shadow:0 12px 30px #11100a24;max-height:360px;overflow:auto}
.method-opt{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;padding:9px 10px;border-radius:9px;cursor:pointer;color:var(--ink)}
.method-opt b{font-weight:600}
.method-opt small{grid-column:2;color:var(--muted);line-height:1.35}
.method-opt:hover,.method-opt:focus{background:var(--soft);outline:none}
.method-opt[aria-selected="true"]{background:var(--soft)}
.method-hint{font-size:12.5px;color:var(--muted);margin-top:6px;line-height:1.4;min-height:0}
#trainAdvanced{border-top:1px solid var(--line);padding-top:10px}
.cpt-safety{grid-column:1/-1;border:1px solid var(--line);border-radius:10px;padding:12px;background:var(--soft);display:grid;gap:7px}
.cpt-safety strong{font-size:13px}.cpt-safety p,.cpt-safety-note{margin:0;color:var(--muted);font-size:12px;line-height:1.45}
.cpt-safety .btn{justify-self:start}
#trainAdvanced>summary{cursor:pointer;font-weight:600;list-style:none;display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;color:var(--ink)}
#trainAdvanced>summary::-webkit-details-marker{display:none}
#trainAdvanced>summary::before{content:"▸";color:var(--muted);transition:transform .15s}
#trainAdvanced[open]>summary::before{transform:rotate(90deg)}
.adv-sub{font-weight:400;font-size:12.5px;color:var(--muted)}
.adv-body{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-top:12px;align-items:start}
.adv-body>.split{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:12px;grid-column:1/-1}
.adv-body>.split>.field,.adv-body>.field{margin:0;min-width:0}
.adv-body .form-copy{grid-column:1/-1;color:var(--muted);font-size:13px;line-height:1.45}
.adv-body>.field:has(input[type=checkbox]){align-self:center}
.train-notes{display:grid;gap:10px;margin:0 0 14px}
.train-notes:empty{display:none}
.train-notes .note{margin:0}
.train-monitors{display:grid;gap:12px;margin:0 0 14px}
.mon-head{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.status-chip{font-size:12px;font-weight:600;padding:4px 10px;border-radius:99px;text-transform:capitalize;background:var(--soft);color:var(--muted)}
.mon-meta{font-size:12.5px;color:var(--muted);overflow-wrap:anywhere}
.mon-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.mon-card{padding:14px 16px;background:var(--paper);border:1px solid var(--line);border-radius:13px;box-shadow:var(--shadow);min-width:0}
.mon-title{display:flex;justify-content:space-between;align-items:baseline;gap:10px;font-weight:600;font-size:14px;color:var(--ink)}
.mon-value{font-variant-numeric:tabular-nums;font-size:15px;color:var(--ink);white-space:nowrap}
.chart{width:100%;height:auto;display:block;margin-top:10px;color:var(--ink);overflow:visible}
.chart .grid{stroke:var(--line);stroke-width:1}
.chart .axis{fill:var(--muted);font-size:11px;font-family:inherit}
.mon-legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin-top:8px}
.mon-legend span{display:inline-flex;align-items:center;gap:6px}
.mon-legend i{display:inline-block;width:16px;height:0;border-top:2px solid currentColor}
.mon-legend i[style*="dashed"]{border-top-style:dashed}
.tiles{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:12px}
.tile{padding:10px 12px;border-radius:10px;background:var(--soft);min-width:0}
.tile span{display:block;font-size:12px;color:var(--muted)}
.tile b{display:block;font-size:19px;font-variant-numeric:tabular-nums;color:var(--ink);overflow-wrap:anywhere}
.progress{height:8px;border-radius:99px;background:var(--soft);overflow:hidden;margin-top:14px;border:1px solid var(--line)}
.progress i{display:block;height:100%;width:0;background:var(--accent);transition:width .4s ease}
#progressText{margin-top:8px}
.mon-wide{grid-column:1/-1}
#pipelineTable{width:100%;border-collapse:collapse;font-size:13px;margin-top:10px}
#pipelineTable th,#pipelineTable td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
#pipelineTable th{color:var(--muted);font-weight:600;font-size:12px}
.bench-checks{display:grid;gap:6px;margin-top:4px}
.bench-checks label{display:flex;gap:8px;align-items:center;font-size:13.5px;cursor:pointer}
.train-run-output{margin-top:0}
@media (max-width:900px){.mon-grid{grid-template-columns:1fr}.bar-actions{justify-content:stretch}.bar-actions .button-row{width:100%}.bar-actions .button-row .btn{flex:1}}
@media (max-width:520px){#trainBar{padding:14px}.tile b{font-size:17px}}
`;

  function injectStyles() {
    var style = document.createElement("style");
    style.id = "forge-training-ui-css";
    style.textContent = STYLE;
    document.head.append(style);
  }

  // ---- Boot ---------------------------------------------------------------------

  function boot() {
    var page = $("page-train");
    var monitorPanel = $("trn-panel-monitor");
    if (!page || !monitorPanel || !$("startTrain")) return;
    try {
      injectStyles();
      buildAutoTrainCard();
      updateAutoChip();
      $("startTrain").onclick = function (event) {
        if (event) event.preventDefault();
        startRun($("startTrain"));
      };
      if (!$("trainMonitors")) {
        var monitors = buildMonitors();
        var hero = monitorPanel.querySelector(".mon-hero");
        if (hero) hero.after(monitors);
        else monitorPanel.prepend(monitors);
      }
      var ready = window.forgeReloadResetPromise;
      if (ready) {
        resetReady = false;
        $("startTrain").disabled = true;
        ready.then(function (ok) {
          resetReady = ok !== false;
          $("startTrain").disabled = !resetReady;
          if (resetReady) {
            tick();
            timer = window.setInterval(tick, POLL_MS);
          }
        }, function () {
          resetReady = false;
          $("startTrain").disabled = true;
        });
      } else {
        tick();
        timer = window.setInterval(tick, POLL_MS);
      }
    } catch (err) {
      console.error("Training workspace could not be arranged:", err);
      return;
    }

    document.addEventListener("visibilitychange", function () { if (!document.hidden) tick(); });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();

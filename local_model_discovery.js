/* Forge local model discovery: scans supported local checkpoint folders and local inference runtimes. */
(function () {
  "use strict";
  if (window.__forgeLocalModelDiscovery) return;
  window.__forgeLocalModelDiscovery = true;

  var $ = function (selector, root) { return (root || document).querySelector(selector); };
  var $$ = function (selector, root) { return Array.prototype.slice.call((root || document).querySelectorAll(selector)); };
  var state = { models: [], busy: false, filter: "" };
  var style = document.createElement("style");
  style.id = "forge-local-model-discovery-css";
  style.textContent = [
    ".forge-local-discovery{grid-column:1/-1;min-width:0}",
    ".forge-local-discovery-head{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}",
    ".forge-local-discovery-head .form-title{margin:0}",
    ".forge-local-discovery-tools{display:flex;gap:7px;align-items:center;flex-wrap:wrap;margin:12px 0}",
    ".forge-local-discovery-tools input{flex:1;min-width:180px}",
    ".forge-local-discovery-meta{font-size:9px;color:#89938a;line-height:1.5;margin-top:7px}",
    ".forge-local-discovery-list{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}",
    ".forge-local-model{min-width:0;padding:11px;border:1px solid #e6ebe4;border-radius:8px;background:#fcfdfb}",
    ".forge-local-model-top{display:flex;align-items:flex-start;justify-content:space-between;gap:8px}",
    ".forge-local-model strong{display:block;min-width:0;color:#354137;font-size:10px;overflow-wrap:anywhere}",
    ".forge-local-model small{display:block;color:#8b958c;font-size:8px;margin-top:4px;overflow-wrap:anywhere}",
    ".forge-local-model-path{margin-top:6px;color:#9aa39a;font:8px ui-monospace,SFMono-Regular,Menlo,monospace;overflow-wrap:anywhere}",
    ".forge-local-model-actions{display:flex;gap:6px;flex-wrap:wrap;margin-top:9px}",
    ".forge-local-model-actions button{border:1px solid #dfe7dd;border-radius:6px;background:#fff;color:#526653;padding:5px 8px;font-size:8px;cursor:pointer}",
    ".forge-local-model-actions button:hover{background:#edf4ec}",
    ".forge-local-model-chip{flex:none;padding:3px 6px;border-radius:5px;background:#edf3ed;color:#5d755f;font-size:8px}",
    ".forge-local-discovery-warning{margin-top:8px;color:#9a7041;font-size:8.5px;line-height:1.5}",
    ".forge-local-discovery-empty{padding:13px;border:1px dashed #e3e9e1;border-radius:8px;text-align:center;color:#929b93;font-size:9px;line-height:1.5}",
    "@media(max-width:700px){.forge-local-discovery-list{grid-template-columns:1fr}}"
  ].join("");
  document.head.appendChild(style);

  function el(tag, cls, text) {
    var item = document.createElement(tag);
    if (cls) item.className = cls;
    if (text !== undefined) item.textContent = String(text);
    return item;
  }
  function formatBytes(bytes) {
    var n = Number(bytes) || 0;
    if (n <= 0) return "Size unavailable";
    var units = ["B", "KB", "MB", "GB", "TB"], i = 0;
    while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
    return n.toFixed(i > 1 ? 1 : 0) + " " + units[i];
  }
  function api(path) {
    return fetch(path, { headers: { Accept: "application/json" } }).then(function (response) {
      return response.json().catch(function () { return {}; }).then(function (data) {
        if (!response.ok) throw new Error(data.detail || ("Request failed (" + response.status + ")."));
        return data;
      });
    });
  }
  function go(page) {
    if (typeof window.go === "function") window.go(page);
  }
  function useCheckpoint(model, destination) {
    var field = destination === "train" ? $("#trainModel") : $("#exportModel");
    if (!field || !model.path) return;
    field.value = model.path;
    field.dispatchEvent(new Event("input", { bubbles: true }));
    field.dispatchEvent(new Event("change", { bubbles: true }));
    go(destination);
  }
  function useRuntime(model) {
    var name = $("#remoteModel"), kind = $("#remoteKind"), endpoint = $("#remoteEndpoint");
    if (name) name.value = model.id;
    if (kind) kind.value = model.source === "Ollama" ? "ollama" : "openai_compatible";
    if (endpoint && model.source === "Ollama" && !endpoint.value.trim()) endpoint.value = "http://localhost:11434";
    go("compute");
    var result = $("#remoteTestResult");
    if (result) result.textContent = "Selected " + model.source + " model " + model.id + ". Save the connection settings before using it.";
  }
  function render() {
    var list = $("#forgeLocalModelList"), meta = $("#forgeLocalModelMeta");
    if (!list) return;
    list.replaceChildren();
    var models = state.models.filter(function (model) {
      return !state.filter || [model.name, model.id, model.source, model.format, model.path].join(" ").toLowerCase().indexOf(state.filter) >= 0;
    });
    if (meta) meta.textContent = state.models.length + " local model(s) found · " +
      state.models.filter(function (m) { return m.kind === "checkpoint"; }).length + " checkpoint(s) · " +
      state.models.filter(function (m) { return m.source === "Ollama"; }).length + " Ollama · " +
      state.models.filter(function (m) { return m.source === "LM Studio"; }).length + " LM Studio";
    if (!models.length) {
      list.appendChild(el("div", "forge-local-discovery-empty", state.models.length ? "No models match this search." : "No local models found yet. Put a checkpoint in ~/Models, use Forge's download, or start Ollama / LM Studio and refresh."));
      return;
    }
    models.forEach(function (model) {
      var card = el("article", "forge-local-model");
      var top = el("div", "forge-local-model-top");
      var copy = el("div");
      copy.append(el("strong", "", model.name || model.id), el("small", "", model.source + " · " + model.format + " · " + formatBytes(model.size_bytes)));
      top.append(copy, el("span", "forge-local-model-chip", model.kind === "runtime" ? "Runtime" : "Checkpoint"));
      card.appendChild(top);
      if (model.path) card.appendChild(el("div", "forge-local-model-path", model.path));
      var actions = el("div", "forge-local-model-actions");
      if (model.kind === "runtime") {
        var run = el("button", "", "Use in Run settings");
        run.type = "button"; run.addEventListener("click", function () { useRuntime(model); });
        actions.appendChild(run);
      } else {
        if ((model.usable_for || []).indexOf("training") >= 0) {
          var train = el("button", "", "Use for training");
          train.type = "button"; train.addEventListener("click", function () { useCheckpoint(model, "train"); });
          actions.appendChild(train);
        }
        if ((model.usable_for || []).indexOf("export") >= 0) {
          var exportButton = el("button", "", "Use for export");
          exportButton.type = "button"; exportButton.addEventListener("click", function () { useCheckpoint(model, "export"); });
          actions.appendChild(exportButton);
        }
        var copyPath = el("button", "", "Copy path");
        copyPath.type = "button";
        copyPath.addEventListener("click", function () {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(model.path).then(function () {
              copyPath.textContent = "Copied";
            }).catch(function () { copyPath.textContent = "Copy unavailable"; });
          } else {
            copyPath.textContent = "Clipboard unavailable";
          }
        });
        actions.appendChild(copyPath);
      }
      card.appendChild(actions);
      list.appendChild(card);
    });
  }
  async function refresh() {
    var button = $("#forgeLocalModelRefresh"), status = $("#forgeLocalModelStatus");
    if (state.busy) return;
    state.busy = true;
    if (button) { button.disabled = true; button.textContent = "Scanning…"; }
    if (status) status.textContent = "Checking known model folders and local runtime APIs…";
    try {
      var data = await api("/api/local-models");
      state.models = Array.isArray(data.models) ? data.models : [];
      render();
      if (status) {
        var warnings = Array.isArray(data.warnings) ? data.warnings : [];
        status.textContent = warnings.length ? warnings.join(" ") : "Local scan completed. Checkpoints and inference-server models are listed separately.";
      }
    } catch (error) {
      if (status) status.textContent = "Local model scan failed: " + (error.message || "Unknown error");
      var list = $("#forgeLocalModelList");
      if (list) list.replaceChildren(el("div", "forge-local-discovery-empty", "Could not scan local models. " + (error.message || "")));
    } finally {
      state.busy = false;
      if (button) { button.disabled = false; button.textContent = "Scan again"; }
    }
  }
  function install() {
    var page = $("#page-compute"), grid = page && $(".prepare-grid", page);
    if (!grid || $("#forgeLocalDiscovery")) return false;
    var card = el("section", "card form-card forge-local-discovery");
    card.id = "forgeLocalDiscovery";
    var head = el("div", "forge-local-discovery-head");
    head.appendChild(el("div", "form-title", "Find local models"));
    var refreshButton = el("button", "btn", "Scan local models");
    refreshButton.id = "forgeLocalModelRefresh"; refreshButton.type = "button";
    refreshButton.addEventListener("click", refresh);
    head.appendChild(refreshButton);
    card.appendChild(head);
    card.appendChild(el("div", "form-copy", "Finds complete checkpoints in Forge, Hugging Face, ~/Models, and common LM Studio folders. Also checks running Ollama and LM Studio servers. GGUF and runtime models are marked inference-only."));
    var tools = el("div", "forge-local-discovery-tools");
    var search = el("input", "input");
    search.type = "search"; search.placeholder = "Filter discovered models…"; search.setAttribute("aria-label", "Filter discovered local models");
    search.addEventListener("input", function () { state.filter = search.value.trim().toLowerCase(); render(); });
    var meta = el("span", "forge-local-discovery-meta", "Not scanned yet");
    meta.id = "forgeLocalModelMeta";
    tools.append(search, meta);
    card.appendChild(tools);
    var status = el("div", "forge-local-discovery-warning", "Scan to find local models.");
    status.id = "forgeLocalModelStatus";
    card.appendChild(status);
    var list = el("div", "forge-local-discovery-list");
    list.id = "forgeLocalModelList";
    card.appendChild(list);
    grid.insertBefore(card, grid.firstChild);
    refresh();
    return true;
  }
  function boot() {
    if (install()) return;
    var attempts = 0;
    var timer = window.setInterval(function () {
      attempts++;
      if (install() || attempts > 40) window.clearInterval(timer);
    }, 250);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();

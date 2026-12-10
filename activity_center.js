/* Forge activity center: live task cards, richer progress, and notification controls. */
(function () {
  "use strict";
  if (window.__forgeActivityCenter) return;
  window.__forgeActivityCenter = true;
  var $ = function (id) { return document.getElementById(id); };
  var ACTIVE = new Set(["queued", "running", "paused", "canceling"]);
  var jobs = [], downloads = [], busy = false, lastSignature = "", currentView = "activity";
  var style = document.createElement("style");
  style.id = "forge-activity-center-css";
  style.textContent = [
    ".notifications-panel{width:min(490px,calc(100vw - 28px))}",
    ".forge-activity{padding:12px 0 10px;border-bottom:1px solid #edf0eb}",
    ".forge-activity-head{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:9px}",
    ".forge-activity-head strong{font-size:10px;color:#364038}",
    ".forge-activity-count{font-size:9px;color:#8a948b}",
    ".forge-activity-empty{padding:13px 10px;text-align:center;border:1px dashed #e4e9e2;border-radius:8px;color:#929b92;font-size:10px}",
    ".forge-task{padding:10px;border:1px solid #e8ece6;border-radius:9px;background:#fcfdfb;margin-top:7px}",
    ".forge-task-top{display:flex;align-items:flex-start;justify-content:space-between;gap:10px}",
    ".forge-task-name{min-width:0;font-size:10px;font-weight:650;color:#303a32;overflow-wrap:anywhere}",
    ".forge-task-meta{margin-top:3px;color:#8c968d;font-size:9px;line-height:1.45}",
    ".forge-task-state{flex:none;border-radius:5px;padding:3px 6px;background:#f0f2ee;color:#68736a;font-size:8px;text-transform:capitalize}",
    ".forge-task-state.running{background:#edf3fb;color:#38669d}.forge-task-state.completed{background:#eaf3ed;color:#42785e}.forge-task-state.failed{background:#fbedeb;color:#b04739}.forge-task-state.paused{background:#fff3df;color:#8a6529}",
    ".forge-task-progress{height:5px;background:#e9ede7;border-radius:20px;overflow:hidden;margin-top:9px}",
    ".forge-download-task .forge-task-progress{height:10px}",
    ".forge-task-progress i{display:block;height:100%;width:0;background:#5d8a67;border-radius:20px;transition:width .25s ease}",
    ".forge-task-progress.indeterminate i{width:34%;animation:forge-progress-sweep 1.4s ease-in-out infinite}",
    "@keyframes forge-progress-sweep{from{transform:translateX(-110%)}to{transform:translateX(320%)}}",
    ".forge-task-foot{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:7px;color:#8c968d;font-size:9px}",
    ".forge-task-actions{display:flex;gap:5px}.forge-task-actions button{border:1px solid #e2e8e0;background:#fff;color:#69756b;border-radius:5px;padding:4px 7px;font-size:8px;cursor:pointer}",
    ".forge-task-actions button:hover{background:#f0f4ef}.forge-task-actions button:disabled{opacity:.45;cursor:default}",
    ".forge-task-error{margin-top:7px;color:#ae493d;font-size:9px;line-height:1.4;overflow-wrap:anywhere}",
    ".forge-notif-tabs{display:flex;gap:5px;padding-top:11px}.forge-notif-tabs button{border:1px solid transparent;background:transparent;color:#8b958c;padding:5px 9px;border-radius:6px;font-size:9px;cursor:pointer}",
    ".forge-notif-tabs button[aria-selected=true]{background:#eef3ed;border-color:#e2e9df;color:#405c45;font-weight:650}",
    ".forge-activity[hidden],.notification-list[hidden]{display:none!important}",
    ".notification-actions .update-btn:focus-visible,.forge-task-actions button:focus-visible,.forge-notif-tabs button:focus-visible{outline:2px solid #467b55;outline-offset:2px}",
    "@media(prefers-reduced-motion:reduce){.forge-task-progress i{transition:none;animation:none!important}}"
  ].join("");
  document.head.appendChild(style);

  function safeText(value, fallback) { return value === null || value === undefined || value === "" ? (fallback || "") : String(value); }
  function fmtDuration(seconds) {
    if (!Number.isFinite(Number(seconds)) || Number(seconds) < 0) return "";
    var s = Math.round(Number(seconds)), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    if (h) return h + "h " + String(m).padStart(2, "0") + "m";
    if (m) return m + "m " + String(r).padStart(2, "0") + "s";
    return r + "s";
  }
  function fmtBytes(value) {
    var n = Number(value);
    if (!Number.isFinite(n) || n < 0) return "—";
    var units = ["B", "KB", "MB", "GB", "TB"], i = 0;
    while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
    return (i ? n.toFixed(1) : Math.round(n)) + " " + units[i];
  }
  function kindName(kind) { return ({training:"Training",evaluation:"Evaluation",export:"Export",download:"Download"})[kind] || "Forge task"; }
  function api(path, options) {
    return fetch(path, options || {}).then(function (response) {
      return response.json().catch(function () { return {}; }).then(function (data) {
        if (!response.ok) throw new Error(data.detail || ("Request failed (" + response.status + ")"));
        return data;
      });
    });
  }
  function makeTask(task, type) {
    var card = document.createElement("article");
    card.className = "forge-task" + (type === "download" ? " forge-download-task" : "");
    var top = document.createElement("div"); top.className = "forge-task-top";
    var copy = document.createElement("div"); copy.style.minWidth = "0";
    var name = document.createElement("div"); name.className = "forge-task-name";
    name.textContent = safeText(task.model || task.format || task.name, kindName(type));
    var meta = document.createElement("div"); meta.className = "forge-task-meta";
    var details = [];
    if (task.id) details.push("#" + String(task.id).slice(0, 10));
    if (task.current_stage || task.stage) details.push(task.current_stage || task.stage);
    if (type === "download" && task.total_bytes) details.push(fmtBytes(task.downloaded_bytes) + " / " + fmtBytes(task.total_bytes));
    if (task.step != null && (task.iterations || task.total_steps)) details.push(task.step + " / " + (task.iterations || task.total_steps) + " steps");
    if (task.eta_seconds != null) details.push("ETA " + fmtDuration(task.eta_seconds));
    if (task.current_file) details.push(task.current_file);
    if (task.tokens_per_second) details.push(task.tokens_per_second + " tok/s");
    meta.textContent = details.join(" · ") || (type === "download" ? "Preparing model files" : "Working");
    copy.append(name, meta);
    var state = document.createElement("span"); state.className = "forge-task-state " + safeText(task.status, "queued").toLowerCase();
    state.textContent = safeText(task.status, "queued"); top.append(copy, state); card.appendChild(top);

    var bar = document.createElement("div"); bar.className = "forge-task-progress";
    var fill = document.createElement("i");
    var progressValue = type === "download" ? task.percent : task.progress;
    var hasProgress = Number.isFinite(Number(progressValue)) && progressValue !== null && progressValue !== "";
    var percent = hasProgress ? Math.max(0, Math.min(100, Number(progressValue))) : null;
    if (percent === null) bar.classList.add("indeterminate"); else fill.style.width = percent + "%";
    bar.setAttribute("role", "progressbar"); bar.setAttribute("aria-label", kindName(type) + " progress");
    bar.setAttribute("aria-valuemin", "0"); bar.setAttribute("aria-valuemax", "100");
    if (percent !== null) bar.setAttribute("aria-valuenow", String(Math.round(percent)));
    else bar.setAttribute("aria-valuetext", "Progress not yet reported");
    bar.appendChild(fill); card.appendChild(bar);

    var foot = document.createElement("div"); foot.className = "forge-task-foot";
    var progressLabel = document.createElement("span");
    progressLabel.textContent = percent === null ? "Progress calculating…" : Math.round(percent) + "% complete";
    var actions = document.createElement("span"); actions.className = "forge-task-actions";
    var open = document.createElement("button"); open.type = "button"; open.textContent = "View";
    open.addEventListener("click", function () {
      var page = type === "training" ? "train" : type === "evaluation" ? "evaluate" : type === "export" ? "export" : "compute";
      if (typeof window.go === "function") window.go(page);
      if (task.id && type === "evaluation") { try { localStorage.setItem("forge.activeEvaluation", task.id); } catch (_) {} }
      if (task.id && type !== "download") { try { localStorage.setItem("forge.activeJob", task.id); } catch (_) {} }
      var panel = $("notifPanel"); if (panel) panel.classList.add("hidden");
      var button = $("notifBtn"); if (button) button.setAttribute("aria-expanded", "false");
    });
    actions.appendChild(open);
    if (task.id && type !== "download" && ["running","queued","paused"].includes(task.status)) {
      var control = document.createElement("button"); control.type = "button";
      control.textContent = task.status === "paused" ? "Resume" : "Pause";
      control.addEventListener("click", async function () {
        control.disabled = true;
        try {
          await api("/api/jobs/" + encodeURIComponent(task.id) + "/control", {
            method:"POST", headers:{"Content-Type":"application/json"},
            body:JSON.stringify({action:task.status === "paused" ? "resume" : "pause"})
          });
          await refresh();
        } catch (error) { control.disabled = false; if (typeof window.toast === "function") window.toast(error.message, "error"); }
      });
      actions.appendChild(control);
      var cancel = document.createElement("button"); cancel.type = "button"; cancel.textContent = "Stop";
      cancel.addEventListener("click", async function () {
        if (!window.confirm("Stop this " + kindName(type).toLowerCase() + " task?")) return;
        cancel.disabled = true;
        try {
          await api("/api/jobs/" + encodeURIComponent(task.id) + "/control", {
            method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({action:"cancel"})
          });
          await refresh();
        } catch (error) { cancel.disabled = false; if (typeof window.toast === "function") window.toast(error.message, "error"); }
      });
      actions.appendChild(cancel);
    }
    foot.append(progressLabel, actions); card.appendChild(foot);
    if (task.error || (task.message && task.status === "failed")) {
      var err = document.createElement("div"); err.className = "forge-task-error";
      err.textContent = safeText(task.error || task.message); card.appendChild(err);
    }
    return card;
  }

  function installPanel() {
    var panel = $("notifPanel"), list = $("notifList");
    if (!panel || !list || $("forgeActivity")) return;
    var activity = document.createElement("section"); activity.className = "forge-activity";
    activity.id = "forgeActivity"; activity.setAttribute("aria-label", "Live task progress");
    var head = document.createElement("div"); head.className = "forge-activity-head";
    var title = document.createElement("strong"); title.textContent = "IN PROGRESS";
    var count = document.createElement("span"); count.className = "forge-activity-count";
    count.id = "forgeActivityCount"; count.textContent = "Checking tasks…"; head.append(title, count);
    var cards = document.createElement("div"); cards.id = "forgeActivityCards"; activity.append(head, cards);
    var tabs = document.createElement("div"); tabs.className = "forge-notif-tabs"; tabs.setAttribute("role", "tablist");
    function makeTab(label, view) {
      var tab = document.createElement("button"); tab.type = "button"; tab.textContent = label;
      tab.setAttribute("role", "tab");
      tab.addEventListener("click", function () { selectTab(view); });
      return tab;
    }
    var activityTab = makeTab("Activity", "activity");
    var downloadsTab = makeTab("Downloads", "downloads");
    var historyTab = makeTab("History", "history");
    function selectTab(which) {
      currentView = which;
      var history = which === "history";
      activity.hidden = history; list.hidden = !history;
      [activityTab, downloadsTab, historyTab].forEach(function (tab) {
        tab.setAttribute("aria-selected", String(tab === (which === "activity" ? activityTab : which === "downloads" ? downloadsTab : historyTab)));
      });
      if (!history) renderActivity();
    }
    tabs.append(activityTab, downloadsTab, historyTab); panel.insertBefore(tabs, list); panel.insertBefore(activity, list);
    selectTab("activity");
  }

  function renderActivity() {
    var cards = $("forgeActivityCards"), count = $("forgeActivityCount"); if (!cards || !count) return;
    var isDownloadsView = currentView === "downloads";
    var activeJobs = jobs.filter(function (job) { return ACTIVE.has(job.status); });
    var activeDownloads = isDownloadsView ? downloads.slice(0, 8) : downloads.filter(function (item) { return item.status === "downloading"; });
    var all = (isDownloadsView ? [] : activeJobs.map(function (job) { return {task:job,type:job.kind}; }))
      .concat(activeDownloads.map(function (item) { return {task:item,type:"download"}; }));
    count.textContent = all.length + (isDownloadsView ? " recent" : " active"); cards.replaceChildren();
    if (!all.length) {
      var empty = document.createElement("div"); empty.className = "forge-activity-empty";
      empty.textContent = isDownloadsView ? "No model downloads recorded in this session yet." : "No active tasks. Training, evaluations, exports, and model downloads will appear here.";
      cards.appendChild(empty); return;
    }
    if (!isDownloadsView) {
      all.sort(function (a,b) {
        var order = {running:0,downloading:0,queued:1,paused:2,canceling:3};
        return (order[a.task.status] ?? 4) - (order[b.task.status] ?? 4);
      });
    }
    all.forEach(function (entry) { cards.appendChild(makeTask(entry.task, entry.type)); });
  }

  async function refresh() {
    if (busy || document.visibilityState === "hidden") return;
    busy = true;
    try {
      var results = await Promise.allSettled([api("/api/jobs"), api("/api/downloads")]);
      if (results[0].status === "fulfilled") jobs = Array.isArray(results[0].value.jobs) ? results[0].value.jobs : [];
      if (results[1].status === "fulfilled") downloads = Array.isArray(results[1].value.downloads) ? results[1].value.downloads : [];
      var signature = JSON.stringify([
        jobs.map(function(j){return [j.id,j.status,j.progress,j.step,j.current_stage,j.eta_seconds,j.error];}),
        downloads.map(function(d){return [d.model,d.status,d.percent,d.current_file,d.error];})
      ]);
      if (signature !== lastSignature) { lastSignature = signature; renderActivity(); }
    } catch (_) {
      // Existing Forge UI remains usable if the backend is temporarily unavailable.
    } finally { busy = false; }
  }

  function init() {
    installPanel(); refresh(); window.setInterval(refresh, 2500);
    document.addEventListener("visibilitychange", function () { if (!document.hidden) refresh(); });
    var panel = $("notifPanel");
    if (panel) {
      var observer = new MutationObserver(function () { if (!panel.classList.contains("hidden")) refresh(); });
      observer.observe(panel, {attributes:true,attributeFilter:["class"]});
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
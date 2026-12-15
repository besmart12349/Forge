/* Forge Advanced · playground, custom evaluations, quantization, storage, diagnostics, and Intelligence. */
(function () {
  "use strict";
  if (window.__forgeAdvanced) return;
  window.__forgeAdvanced = true;
  var $ = function (selector, root) { return (root || document).querySelector(selector); };
  var $$ = function (selector, root) { return Array.prototype.slice.call((root || document).querySelectorAll(selector)); };
  var advanced = { models: [], experiments: [], datasets: [] };

  var style = document.createElement("style");
  style.id = "forge-advanced-css";
  style.textContent = [
    ".fa-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;align-items:start}",
    ".fa-card{background:#fff;border:1px solid #e4e9e2;border-radius:11px;overflow:hidden;margin-bottom:12px;min-width:0}",
    ".fa-head{padding:12px 14px;border-bottom:1px solid #edf0eb}.fa-head strong{display:block;color:#3b473d;font-size:10.5px}.fa-head small{display:block;margin-top:3px;color:#929b93;font-size:8.5px}",
    ".fa-body{padding:13px 14px}.fa-field{display:grid;gap:4px;min-width:0}.fa-field label{font-size:8.5px;color:#879187;font-weight:600}",
    ".fa-input,.fa-select,.fa-textarea{width:100%;height:32px;border:1px solid #e3e8e1;border-radius:6px;background:#fff;padding:0 8px;color:#374239;font:10px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;min-width:0;outline:none}",
    ".fa-textarea{height:auto;min-height:78px;padding:8px;line-height:1.5;resize:vertical}.fa-input:focus,.fa-select:focus,.fa-textarea:focus{border-color:#abc2aa;box-shadow:0 0 0 2px #709b7519}",
    ".fa-fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px;margin-bottom:10px}",
    ".fa-btn{min-height:30px;padding:6px 10px;border:1px solid #e1e7df;border-radius:7px;background:#fff;color:#5f6d62;font-size:9px;font-weight:600;cursor:pointer}.fa-btn:hover{background:#f2f5f0;border-color:#cfdbcd}.fa-btn.primary{background:#eaf2e9;color:#456449;border-color:#d4e2d2}.fa-btn:disabled{opacity:.45;cursor:not-allowed}",
    ".fa-row{display:flex;align-items:center;gap:8px;padding:9px 0;border-bottom:1px solid #f0f2ef;min-width:0}.fa-row:last-child{border-bottom:0}.fa-copy{flex:1;min-width:0}.fa-copy strong{display:block;color:#405044;font-size:9.5px;overflow-wrap:anywhere}.fa-copy small{display:block;color:#929c93;font-size:8.5px;margin-top:3px;overflow-wrap:anywhere}",
    ".fa-empty{padding:12px;border:1px dashed #e4e9e2;border-radius:8px;color:#929b93;text-align:center;font-size:9px;line-height:1.5}",
    ".fa-result{margin-top:9px;padding:10px;border:1px solid #e5ebe3;border-radius:8px;background:#f9fbf8;color:#68756a;font-size:9px;line-height:1.55;overflow-wrap:anywhere}.fa-result strong{color:#344337}",
    ".fa-answer{white-space:pre-wrap;max-height:300px;overflow:auto;padding:10px;border-radius:8px;background:#f7f9f6;border:1px solid #e9eee7;color:#455147;font-size:10px;line-height:1.6}",
    ".fa-metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px;margin-top:9px}.fa-metric{padding:8px;border:1px solid #e9eee7;border-radius:7px;background:#fff}.fa-metric small{display:block;color:#939d94;font-size:7.5px;text-transform:uppercase;letter-spacing:.06em}.fa-metric strong{display:block;margin-top:4px;color:#3c493f;font-size:13px}",
    ".fa-table{width:100%;border-collapse:collapse;font-size:8.5px}.fa-table th,.fa-table td{padding:8px 6px;text-align:left;border-bottom:1px solid #edf0eb;vertical-align:top}.fa-table th{font-size:8px;color:#929b93}.fa-table td{color:#526055}.fa-table tr:last-child td{border-bottom:0}",
    ".fa-pill{display:inline-flex;padding:3px 6px;border-radius:5px;background:#eef3ed;color:#647465;font-size:8px;white-space:nowrap}.fa-pill.warn{background:#fff3e3;color:#8c6a32}.fa-pill.bad{background:#fbedeb;color:#a74d42}",
    ".fa-action-row{display:flex;gap:6px;flex-wrap:wrap;align-items:center}.fa-code{font:8.5px ui-monospace,SFMono-Regular,Menlo,monospace;color:#8d988e;overflow-wrap:anywhere}",
    ".fa-column{display:grid;gap:12px}.fa-model-label{font-size:8px;color:#929c93;letter-spacing:.07em;text-transform:uppercase;font-weight:650;margin-bottom:5px}",
    "@media(max-width:900px){.fa-grid{grid-template-columns:minmax(0,1fr)}}@media(max-width:600px){.fa-fields{grid-template-columns:minmax(0,1fr)}.fa-metrics{grid-template-columns:repeat(2,minmax(0,1fr))}}"
  ].join("");
  document.head.appendChild(style);

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function btn(text, action, primary) {
    var b = el("button", "fa-btn" + (primary ? " primary" : ""), text);
    b.type = "button"; if (action) b.addEventListener("click", action); return b;
  }
  function card(parent, title, subtitle) {
    var root = el("section", "fa-card"), head = el("div", "fa-head"), body = el("div", "fa-body");
    head.append(el("strong", "", title), el("small", "", subtitle || ""));
    root.append(head, body); parent.appendChild(root); return body;
  }
  function field(parent, labelText, control) {
    var wrap = el("div", "fa-field"); wrap.append(el("label", "", labelText), control); parent.appendChild(wrap); return control;
  }
  function api(path, options) {
    return fetch(path, options || {}).then(function (response) {
      return response.json().catch(function () { return {}; }).then(function (data) {
        if (!response.ok) throw new Error(data.detail || ("Request failed (" + response.status + ")"));
        return data;
      });
    });
  }
  function post(path, body, method) {
    return api(path, { method: method || "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  }
  function toast(message, type) {
    if (typeof window.toast === "function") window.toast(message, type || "info");
    else console.log("[Forge]", message);
  }
  function nav(name) { if (typeof window.go === "function") window.go(name); }
  function bytes(value) {
    var n = Number(value) || 0;
    if (n < 1048576) return (n / 1024).toFixed(1) + " KB";
    if (n < 1073741824) return (n / 1048576).toFixed(1) + " MB";
    return (n / 1073741824).toFixed(2) + " GB";
  }
  function kv(parent, key, value) {
    var row = el("div", "fl-kv");
    row.append(el("span", "", key), el("span", "", value === null || value === undefined || value === "" ? "—" : String(value)));
    parent.appendChild(row);
  }
  function addPage(name, title, eyebrow, sub) {
    var main = $("main"), navList = $(".sidebar .nav");
    if (!main || !navList) return null;
    if ($("#page-" + name)) return $("#page-" + name);
    var item = document.createElement("button"); item.type = "button"; item.dataset.page = name;
    item.innerHTML = '<span class="number">↗</span><span>' + title + '</span>';
    item.addEventListener("click", function () { nav(name); });
    navList.appendChild(item);
    var page = el("section", "page"); page.id = "page-" + name;
    var head = el("div", "page-head"); head.append(el("div", "eyebrow", eyebrow), el("h1", "", title), el("div", "sub", sub));
    page.appendChild(head); main.appendChild(page); return page;
  }
  function currentEndpoint() { return sessionStorage.getItem("forge.endpoint") || null; }
  function currentKey() { return sessionStorage.getItem("forge.key") || null; }
  function currentRuntime() {
    var runtime = $("#chatRuntime");
    return runtime ? runtime.value : "mlx";
  }
  function modelOptions() {
    return advanced.models.filter(function (m) { return m.model && (m.kind === "adapter" || m.kind === "base_model" || m.kind === "export"); });
  }
  function fillModelInput(input) {
    var list = $("#faModelOptions");
    if (!list) return;
    list.replaceChildren();
    modelOptions().forEach(function (m) {
      var option = document.createElement("option");
      option.value = m.model;
      option.label = m.title + " · " + m.kind + " · " + m.status;
      list.appendChild(option);
    });
    if (!input.value && modelOptions().length) input.value = modelOptions()[0].model;
  }
  function adapterFor(model, runtime, selector) {
    if (runtime === "ollama" || runtime === "openai_compatible" || !selector) return null;
    var entry = advanced.models.find(function (m) { return m.id === $(selector).value; });
    return entry && entry.kind === "adapter" && entry.model === model && entry.status === "completed" && entry.adapter_exists ? entry.path : null;
  }
  function fillAdapterSelectors() {
    ["#faPlayAdapterA", "#faPlayAdapterB"].forEach(function (selector) {
      var select = $(selector); if (!select) return;
      var previous = select.value, modelSelector = selector.endsWith("A") ? "#faPlayModelA" : "#faPlayModelB";
      var model = $(modelSelector).value;
      select.replaceChildren();
      var base = document.createElement("option"); base.value = ""; base.textContent = "Base model"; select.appendChild(base);
      advanced.models.filter(function (m) { return m.kind === "adapter" && m.model === model && m.status === "completed" && m.adapter_exists; }).forEach(function (m) {
        var option = document.createElement("option"); option.value = m.id; option.textContent = m.title + " · " + m.run_id; select.appendChild(option);
      });
      if (Array.from(select.options).some(function (o) { return o.value === previous; })) select.value = previous;
    });
  }

  function buildPlayground() {
    var page = addPage("playground", "Model Playground", "Forge Advanced · inference lab", "Run two models against the same prompt and compare output, latency, and approximate throughput.");
    if (!page || page.dataset.faBuilt) return; page.dataset.faBuilt = "1";
    var grid = el("div", "fa-grid");
    var setup = card(grid, "Playground configuration", "Local engines and connected endpoints use your existing Compute settings");
    var global = el("div", "fa-fields");
    var runtime = el("select", "fa-select"); runtime.id = "faPlayRuntime";
    [["mlx","This Mac · MLX"],["transformers","Transformers"],["ollama","Ollama"],["openai_compatible","OpenAI-compatible"]].forEach(function (x) { var o=document.createElement("option");o.value=x[0];o.textContent=x[1];runtime.appendChild(o); });
    var modelList = document.createElement("datalist"); modelList.id = "faModelOptions"; document.body.appendChild(modelList);
    var modelA = el("input", "fa-input"); modelA.id = "faPlayModelA"; modelA.setAttribute("list","faModelOptions");
    var modelB = el("input", "fa-input"); modelB.id = "faPlayModelB"; modelB.setAttribute("list","faModelOptions");
    var adapterA = el("select","fa-select"); adapterA.id = "faPlayAdapterA";
    var adapterB = el("select","fa-select"); adapterB.id = "faPlayAdapterB";
    field(global,"Runtime",runtime); field(global,"Model A",modelA); field(global,"Adapter A",adapterA);
    field(global,"Model B",modelB); field(global,"Adapter B",adapterB);
    var tokens = el("input","fa-input"); tokens.type="number";tokens.min="16";tokens.max="8192";tokens.value="512";
    field(global,"Maximum output tokens",tokens);tokens.id="faPlayTokens";
    setup.appendChild(global);
    var prompt = el("textarea","fa-textarea");prompt.id="faPlayPrompt";prompt.placeholder="Enter a shared prompt for both models…";prompt.style.minHeight="105px";
    field(setup,"Shared prompt",prompt);
    var compare = btn("Run side-by-side",runPlayground,true);compare.id="faPlayRun";setup.appendChild(compare);
    setup.appendChild(el("div","fa-result","Results are generated using identical prompt, token, temperature, and top-p settings. Response times are measured by Forge's browser client."));
    var outputs = card(grid,"Responses","Latency and approximate word throughput");
    var outGrid = el("div","fa-grid");outGrid.style.gridTemplateColumns="repeat(2,minmax(0,1fr))";
    var a = el("div","fa-column"), b = el("div","fa-column");
    a.append(el("div","fa-model-label","Model A"),el("div","fa-answer","Ready to run."));a.lastChild.id="faPlayAnswerA";
    b.append(el("div","fa-model-label","Model B"),el("div","fa-answer","Ready to run."));b.lastChild.id="faPlayAnswerB";
    var metricsA=el("div","fa-metrics");metricsA.id="faPlayMetricsA";var metricsB=el("div","fa-metrics");metricsB.id="faPlayMetricsB";
    a.appendChild(metricsA);b.appendChild(metricsB);outGrid.append(a,b);outputs.appendChild(outGrid);
    page.append(grid);
    fillModelInput(modelA);fillModelInput(modelB);fillAdapterSelectors();
    modelA.addEventListener("change",fillAdapterSelectors);modelB.addEventListener("change",fillAdapterSelectors);
  }

  async function runPlayground() {
    var prompt = $("#faPlayPrompt").value.trim();
    if (!prompt) { toast("Enter a prompt to run the playground.", "warning"); return; }
    var runtime = $("#faPlayRuntime").value;
    var button = $("#faPlayRun");button.disabled=true;button.textContent="Running…";
    $("#faPlayAnswerA").textContent="Generating…";$("#faPlayAnswerB").textContent="Generating…";
    var base = {
      runtime: runtime, message: prompt, max_tokens: Number($("#faPlayTokens").value) || 512,
      temperature: 0.2, top_p: 0.9, repetition_penalty: 1.0,
      endpoint: currentEndpoint(), api_key: currentKey()
    };
    async function runOne(model, output, metrics, adapterSelector) {
      var start = performance.now();
      try {
        var payload = Object.assign({}, base, { model: model, adapter_path: adapterFor(model, runtime, adapterSelector) });
        var result = await post("/api/chat", payload);
        var elapsed = Math.max(1, performance.now() - start) / 1000;
        var answer = String(result.answer || result.response || "");
        output.textContent = answer || "(The model returned an empty response.)";
        var words = answer.trim() ? answer.trim().split(/\s+/).length : 0;
        metrics.replaceChildren();
        metric(metrics,"Latency",elapsed.toFixed(2)+" s");
        metric(metrics,"Words",words.toLocaleString());
        metric(metrics,"Approx. words/s",(words/elapsed).toFixed(1));
      } catch (error) {
        output.textContent = error.message || "Inference failed.";
        metrics.replaceChildren(metric(metrics,"Status","Failed"));
      }
    }
    function metric(parent,label,value) {
      var item=el("div","fa-metric");item.append(el("small","",label),el("strong","",value));parent.appendChild(item);return item;
    }
    try {
      await Promise.all([
        runOne($("#faPlayModelA").value.trim(),$("#faPlayAnswerA"),$("#faPlayMetricsA"),"#faPlayAdapterA"),
        runOne($("#faPlayModelB").value.trim(),$("#faPlayAnswerB"),$("#faPlayMetricsB"),"#faPlayAdapterB")
      ]);
    } finally { button.disabled=false;button.textContent="Run side-by-side"; }
  }

  function buildCustomBenchmarks() {
    var parent = $("#page-experiments"); if (!parent || $("#faCustomBenchmarks")) return;
    var section = el("section","fa-card");section.id="faCustomBenchmarks";
    var head=el("div","fa-head");head.append(el("strong","","Custom benchmarks"),el("small","","Create your own prompt / expected-answer tests and execute them against any configured runtime."));
    var body=el("div","fa-body");
    var fields=el("div","fa-fields");
    var name=el("input","fa-input");name.id="faCustomName";name.placeholder="e.g. Domain knowledge smoke test";
    var desc=el("input","fa-input");desc.id="faCustomDescription";desc.placeholder="Optional description";
    field(fields,"Benchmark name",name);field(fields,"Description",desc);body.appendChild(fields);
    var items=el("textarea","fa-textarea");items.id="faCustomItems";items.rows=7;
    items.value='[\n  {"prompt":"What is 2 + 2?","expected":"4"},\n  {"prompt":"What is the capital of France?","expected":"Paris"}\n]';
    field(body,"Evaluation examples · JSON array",items);
    var add=btn("Create benchmark",createCustomBenchmark,true);body.appendChild(add);
    var list=el("div");list.id="faCustomList";list.style.marginTop="12px";body.appendChild(list);
    section.append(head,body);parent.appendChild(section);
    loadCustomBenchmarks().catch(function(){});
  }
  async function loadCustomBenchmarks() {
    var target=$("#faCustomList");if(!target)return;
    try {
      var data=await api("/api/lab/custom-benchmarks");target.replaceChildren();
      if(!data.benchmarks.length){target.appendChild(el("div","fa-empty","No custom benchmarks yet."));return;}
      data.benchmarks.forEach(function(item){
        var row=el("div","fa-row");
        var copy=el("div","fa-copy");copy.append(el("strong","",item.name),el("small","",item.item_count+" items · "+item.id+" · "+(item.description||"Custom checks")));
        var run=btn("Run",function(){runCustomBenchmark(item.id);},true);
        var remove=btn("Delete",function(){deleteCustomBenchmark(item.id);});
        row.append(copy,run,remove);target.appendChild(row);
      });
    }catch(error){target.replaceChildren(el("div","fa-empty",error.message));}
  }
  async function createCustomBenchmark() {
    var name=$("#faCustomName").value.trim(),description=$("#faCustomDescription").value.trim();
    try {
      var items=JSON.parse($("#faCustomItems").value);
      if(!Array.isArray(items))throw new Error("Examples must be a JSON array.");
      var result=await post("/api/lab/custom-benchmarks",{name:name,description:description,items:items});
      toast("Custom benchmark created.", "success");await loadCustomBenchmarks();
    }catch(error){toast(error.message||"Could not create benchmark.","error");}
  }
  async function runCustomBenchmark(id) {
    var runtime=$("#faPlayRuntime") ? $("#faPlayRuntime").value : currentRuntime();
    var model=$("#faPlayModelA") ? $("#faPlayModelA").value.trim() : ($("#chatModel") ? $("#chatModel").value.trim() : "");
    if(!model){toast("Choose a model in the Playground first.","warning");nav("playground");return;}
    var adapter=adapterFor(model,runtime);
    try {
      var result=await post("/api/lab/custom-benchmarks/"+encodeURIComponent(id)+"/run",{
        model:model,runtime:runtime,adapter_path:adapter,endpoint:currentEndpoint(),api_key:currentKey(),
        max_tokens:Number($("#faPlayTokens")?.value)||512
      });
      toast("Custom benchmark queued · "+result.items+" items.","success");
      if(typeof window.go==="function")nav("experiments");
      var event=new CustomEvent("forge-lab-refresh");window.dispatchEvent(event);
    }catch(error){toast(error.message,"error");}
  }
  async function deleteCustomBenchmark(id) {
    if(!window.confirm("Delete this custom benchmark definition? Past evaluation results will remain."))return;
    try{await api("/api/lab/custom-benchmarks/"+encodeURIComponent(id),{method:"DELETE"});toast("Custom benchmark deleted.","success");await loadCustomBenchmarks();}
    catch(error){toast(error.message,"error");}
  }

  function buildSystemPage() {
    var page=addPage("system","System & Intelligence","Forge Advanced · operations","Inspect local resources, review quantization artifacts, diagnose dependencies, and request model-backed workspace guidance.");
    if(!page||page.dataset.faBuilt)return;page.dataset.faBuilt="1";
    var grid=el("div","fa-grid");
    var diagnostics=card(grid,"Environment diagnostics","Measured host and installed Python packages");
    var diag=el("div");diag.id="faDiagnostics";diag.appendChild(el("div","fa-empty","Run diagnostics to inspect this host."));
    diagnostics.append(btn("Run diagnostics",loadDiagnostics,true));diagnostics.appendChild(diag);
    var storage=card(grid,"Storage manager","Disk usage by Forge workspace area");
    var report=el("div");report.id="faStorage";report.appendChild(el("div","fa-empty","Load storage usage."));
    storage.append(btn("Refresh storage",loadStorage));storage.appendChild(report);
    var deleteField=el("div","fa-fields");var select=el("select","fa-select");select.id="faDeleteEvaluation";
    field(deleteField,"Delete completed evaluation",select);
    var deleteButton=btn("Delete selected evaluation",deleteSelectedEvaluation);deleteButton.classList.add("danger");
    storage.append(deleteField,deleteButton);
    var quant=card(page,"Quantization analyzer","Forge Ternary artifact quality and storage analysis");
    var quantList=el("div");quantList.id="faQuantReports";quantList.appendChild(el("div","fa-empty","Loading ternary reports…"));
    quant.appendChild(quantList);
    quant.appendChild(el("div","fa-result","Forge Ternary is a Forge-specific storage format. These reconstruction metrics do not establish end-to-end model quality or compatibility with stock MLX-LM / Transformers. Benchmark a supported fused model separately."));
    var intel=card(page,"Forge Intelligence","Optional model-backed analysis using the runtime selected below");
    var summary=el("div");summary.id="faInsights";summary.appendChild(el("div","fa-empty","Review the workspace to generate recommendations."));
    intel.appendChild(btn("Analyze workspace",loadInsights));
    intel.appendChild(summary);
    var assistantFields=el("div","fa-fields");
    var model=el("input","fa-input");model.id="faIntelModel";model.setAttribute("list","faModelOptions");
    var runtime=el("select","fa-select");runtime.id="faIntelRuntime";
    [["mlx","MLX"],["transformers","Transformers"],["ollama","Ollama"],["openai_compatible","OpenAI-compatible"]].forEach(function(x){var o=document.createElement("option");o.value=x[0];o.textContent=x[1];runtime.appendChild(o);});
    field(assistantFields,"Model",model);field(assistantFields,"Runtime",runtime);intel.appendChild(assistantFields);
    var prompt=el("textarea","fa-textarea");prompt.id="faIntelPrompt";prompt.placeholder="Ask about a training run, dataset quality, benchmark regression, or model export…";
    field(intel,"Ask Forge Intelligence",prompt);
    var answer=el("div","fa-answer","Responses are generated only when you submit a request.");answer.id="faIntelAnswer";intel.append(answer,btn("Ask",askForgeIntelligence,true));
    page._refresh=function(){loadDiagnostics();loadStorage();loadQuantization();loadInsights();};
  }
  async function loadDiagnostics() {
    var target=$("#faDiagnostics");if(!target)return;
    target.replaceChildren(el("div","fa-empty","Checking…"));
    try{
      var data=await api("/api/lab/diagnostics");target.replaceChildren();
      kv(target,"Forge version",data.forge_version);kv(target,"Python",data.python);kv(target,"Platform",data.platform);kv(target,"Machine",data.machine);
      kv(target,"Available memory",data.memory&&data.memory.available?bytes(data.memory.available):"Unavailable");
      kv(target,"Free disk",data.disk_free_bytes==null?"Unavailable":bytes(data.disk_free_bytes));
      var packageBox=el("div","fa-result");packageBox.appendChild(el("strong","","Dependencies"));
      Object.keys(data.packages||{}).forEach(function(key){var row=el("div","fa-row");row.append(el("div","fa-copy",key),el("span","fa-pill "+(data.packages[key]?"":"warn"),data.packages[key]?"Installed":"Missing"));packageBox.appendChild(row);});
      target.appendChild(packageBox);
    }catch(error){target.replaceChildren(el("div","fa-empty",error.message));}
  }
  async function loadStorage() {
    var target=$("#faStorage");if(!target)return;
    target.replaceChildren(el("div","fa-empty","Calculating storage usage…"));
    try{
      var data=await api("/api/lab/storage");target.replaceChildren();
      data.groups.forEach(function(item){
        var row=el("div","fa-row");var copy=el("div","fa-copy");copy.append(el("strong","",item.name),el("small","",item.files.toLocaleString()+" files · "+item.path));
        row.append(copy,el("span","fa-pill",bytes(item.bytes)));target.appendChild(row);
      });
      var summary=el("div","fa-result");summary.append(el("strong","","Forge data · "+bytes(data.total_bytes)),
        el("div","","Disk free: "+(data.disk_free_bytes==null?"Unknown":bytes(data.disk_free_bytes))));
      target.appendChild(summary);
      var jobs=await api("/api/lab/experiments");
      var evaluations=jobs.experiments.filter(function(x){return x.kind==="evaluation"&&!["queued","running","paused","canceling"].includes(x.status);});
      var select=$("#faDeleteEvaluation");select.replaceChildren();
      var option=document.createElement("option");option.value="";option.textContent="Choose an evaluation";select.appendChild(option);
      evaluations.forEach(function(job){var o=document.createElement("option");o.value=job.id;o.textContent=(job.model||"Model")+" · "+(job.benchmark||"benchmark")+" · "+job.id;select.appendChild(o);});
    }catch(error){target.replaceChildren(el("div","fa-empty",error.message));}
  }
  async function deleteSelectedEvaluation() {
    var id=$("#faDeleteEvaluation").value;if(!id){toast("Select an evaluation first.","warning");return;}
    if(!window.confirm("Permanently delete evaluation "+id+" and its saved predictions / logs?"))return;
    try{await api("/api/lab/evaluations/"+encodeURIComponent(id),{method:"DELETE"});toast("Evaluation removed.","success");await loadStorage();}
    catch(error){toast(error.message,"error");}
  }
  async function loadQuantization() {
    var target=$("#faQuantReports");if(!target)return;
    target.replaceChildren(el("div","fa-empty","Loading quantization reports…"));
    try{
      var data=await api("/api/lab/quantization");target.replaceChildren();
      if(!data.reports.length){target.appendChild(el("div","fa-empty","No completed Forge Ternary exports were found."));return;}
      data.reports.forEach(function(report){
        var box=el("div","fa-result");
        box.append(el("strong","",report.model||"Ternary model"),el("div","fa-code",report.id+" · "+report.created_at));
        var metrics=el("div","fa-metrics");
        addMetric(metrics,"Storage savings",report.savings_percent==null?"—":report.savings_percent+"%");
        addMetric(metrics,"Relative RMSE",report.relative_rmse==null?"—":Number(report.relative_rmse).toFixed(4));
        addMetric(metrics,"Cosine similarity",report.cosine_similarity==null?"—":Number(report.cosine_similarity).toFixed(5));
        addMetric(metrics,"Zero fraction",report.zero_fraction==null?"—":(Number(report.zero_fraction)*100).toFixed(1)+"%");
        addMetric(metrics,"Group size",report.group_size||"—");
        addMetric(metrics,"Tensors",report.tensor_count||"—");
        box.appendChild(metrics);
        if (Array.isArray(report.tensor_preview) && report.tensor_preview.length) {
          var details = el("details"); var summary = el("summary", "", "Inspect tensor metadata · first " + report.tensor_preview.length);
          summary.style.cursor = "pointer"; details.appendChild(summary);
          var table = el("table", "fa-table"), body = el("tbody");
          report.tensor_preview.forEach(function (tensor) {
            var row = el("tr");
            row.append(el("td", "", tensor.name), el("td", "", Array.isArray(tensor.shape) ? tensor.shape.join(" × ") : "—"), el("td", "", tensor.dtype || "—"));
            body.appendChild(row);
          });
          table.appendChild(body); details.appendChild(table); box.appendChild(details);
        }
        box.appendChild(el("div","fa-muted",report.compatibility));target.appendChild(box);
      });
    }catch(error){target.replaceChildren(el("div","fa-empty",error.message));}
  }
  function addMetric(parent,label,value){var m=el("div","fa-metric");m.append(el("small","",label),el("strong","",value));parent.appendChild(m);}
  async function loadInsights() {
    var target=$("#faInsights");if(!target)return;
    target.replaceChildren(el("div","fa-empty","Reviewing workspace…"));
    try{
      var results=await Promise.all([api("/api/lab/registry"),api("/api/datasets"),api("/api/lab/experiments"),api("/api/lab/storage")]);
      advanced.models=results[0].models||[];advanced.datasets=results[1].datasets||[];advanced.experiments=results[2].experiments||[];
      var suggestions=[];
      var adapters=advanced.models.filter(function(m){return m.kind==="adapter"&&m.status==="completed";});
      var completedEval=advanced.experiments.filter(function(x){return x.kind==="evaluation"&&x.status==="completed";});
      if(adapters.length&&!completedEval.length)suggestions.push("You have completed adapters but no completed benchmark runs in the recorded history. Run a consistent benchmark suite before comparing model quality.");
      if(advanced.experiments.some(function(x){return x.status==="failed";}))suggestions.push("Some experiments failed. Review their saved error messages and logs before repeating the same configuration.");
      if(advanced.datasets.length){
        var profile=await api("/api/lab/datasets/"+encodeURIComponent(advanced.datasets[0].id)+"/profile");
        if(profile.quality_score<85)suggestions.push("The dataset “"+advanced.datasets[0].name+"” scored "+profile.quality_score+"/100 on Forge's sample-based hygiene heuristic. Review duplicate, empty, and short rows before training.");
        else suggestions.push("The latest uploaded dataset passed the current sample-based hygiene checks. Review its field coverage and validation schema before training.");
      }else suggestions.push("Upload a dataset to begin the Prepare → Train → Evaluate → Export workflow.");
      var free=results[3].disk_free_bytes;
      if(free!=null&&free<15*1073741824)suggestions.push("Available disk space is below 15 GB. Review Storage before downloading another large model or exporting checkpoints.");
      if(!advanced.models.some(function(m){return m.favorite;}))suggestions.push("Star frequently used base models and adapters in Model Registry to keep them easy to find.");
      target.replaceChildren();
      suggestions.forEach(function(item){var row=el("div","fa-row");row.append(el("span","fa-pill","Insight"),el("div","fa-copy",item));target.appendChild(row);});
      target.appendChild(el("div","fa-muted","Recommendations are based on local Forge metadata and deterministic checks. They are not a guarantee of model quality."));
      fillModelInput($("#faIntelModel"));
    }catch(error){target.replaceChildren(el("div","fa-empty",error.message));}
  }
  async function askForgeIntelligence() {
    var prompt=$("#faIntelPrompt").value.trim();if(!prompt){toast("Enter a question for Forge Intelligence.","warning");return;}
    var model=$("#faIntelModel").value.trim();
    if(!model){toast("Choose a model first.","warning");return;}
    var answer=$("#faIntelAnswer");answer.textContent="Thinking…";
    try{
      var context={
        models:advanced.models.map(function(m){return {title:m.title,model:m.model,kind:m.kind,status:m.status,tags:m.tags};}),
        datasets:advanced.datasets.map(function(d){return {name:d.name,examples:d.examples,format:d.format,reasoning_rows:d.reasoning_rows};}),
        recent:advanced.experiments.slice(0,12).map(function(j){return {kind:j.kind,model:j.model,status:j.status,benchmark:j.benchmark,score:j.score,error:j.error};})
      };
      var runtime=$("#faIntelRuntime").value;
      var result=await post("/api/chat",{
        runtime:runtime,model:model,message:prompt,
        system:"You are Forge Intelligence, an assistant embedded in the Forge model-development application. Analyze only the workspace facts provided below. Distinguish recorded facts from recommendations. Do not claim a benchmark passed unless it appears as completed with a score. Do not invent memory estimates, compatibility, or training outcomes. Give concise, actionable advice.\n\nWorkspace facts:\n"+JSON.stringify(context),
        adapter_path:adapterFor(model,runtime),endpoint:currentEndpoint(),api_key:currentKey(),
        max_tokens:700,temperature:0.2,top_p:0.9,repetition_penalty:1.0,reasoning_effort:"auto"
      });
      answer.textContent=String(result.answer||result.response||"No response.");
    }catch(error){answer.textContent=error.message||"Forge Intelligence request failed.";}
  }

  async function loadAdvancedData() {
    try{
      var [models,experiments,datasets]=await Promise.all([api("/api/lab/registry"),api("/api/lab/experiments"),api("/api/datasets")]);
      advanced.models=models.models||[];advanced.experiments=experiments.experiments||[];advanced.datasets=datasets.datasets||[];
      fillModelInput($("#faPlayModelA"));fillModelInput($("#faPlayModelB"));fillModelInput($("#faIntelModel"));fillAdapterSelectors();
    }catch(_){}
  }

  function addModelInspector() {
    var page=$("#page-models");if(!page||$("#faModelInspector"))return;
    var section=el("section","fa-card");section.id="faModelInspector";
    var head=el("div","fa-head");head.append(el("strong","","Architecture inspector & model diff"),el("small","","Inspect cached config.json fields or compare training/export metadata."));
    var body=el("div","fa-body");
    var fields=el("div","fa-fields");
    var a=el("select","fa-select");a.id="faCompareA";var b=el("select","fa-select");b.id="faCompareB";
    field(fields,"Model / adapter A",a);field(fields,"Model / adapter B",b);body.appendChild(fields);
    var actions=el("div","fa-action-row");
    actions.append(btn("Compare versions",compareModels,true),btn("Inspect architecture",inspectArchitecture));
    body.appendChild(actions);
    var result=el("div","fa-result");result.id="faModelCompareResult";result.appendChild(el("div","fa-empty","Select entries to compare."));
    body.appendChild(result);section.append(head,body);page.appendChild(section);
    loadAdvancedData().then(fillCompareSelectors);
    window.addEventListener("forge-lab-refresh",fillCompareSelectors);
  }
  function fillCompareSelectors() {
    ["#faCompareA","#faCompareB"].forEach(function(sel){
      var node=$(sel);if(!node)return;var old=node.value;node.replaceChildren();
      advanced.models.forEach(function(m){var o=document.createElement("option");o.value=m.id;o.textContent=(m.title||m.model)+" · "+m.kind;node.appendChild(o);});
      if(advanced.models.some(function(m){return m.id===old;}))node.value=old;
    });
  }
  async function compareModels() {
    var a=$("#faCompareA").value,b=$("#faCompareB").value;if(!a||!b){toast("Select two registry entries.","warning");return;}
    var target=$("#faModelCompareResult");target.textContent="Comparing…";
    try{
      var data=await api("/api/lab/compare-models?a="+encodeURIComponent(a)+"&b="+encodeURIComponent(b));
      target.replaceChildren();
      if(!data.differences.length){target.appendChild(el("strong","","No recorded metadata differences."));return;}
      var table=el("table","fa-table"),body=el("tbody");
      data.differences.forEach(function(d){var row=el("tr");[d.field,d.a==null?"—":d.a,d.b==null?"—":d.b].forEach(function(v){row.appendChild(el("td","",typeof v==="object"?JSON.stringify(v):String(v)));});body.appendChild(row);});
      table.appendChild(body);target.appendChild(table);
    }catch(error){target.textContent=error.message;}
  }
  async function inspectArchitecture() {
    var id=$("#faCompareA").value;if(!id){toast("Select a model entry first.","warning");return;}
    var target=$("#faModelCompareResult");target.textContent="Inspecting config…";
    try{
      var data=await api("/api/lab/registry/"+encodeURIComponent(id)+"/architecture");
      target.replaceChildren(el("strong","","Architecture · "+(data.architecture.model_type||"Unknown model type")));
      var pre=el("pre","fa-answer",JSON.stringify(data.architecture,null,2));pre.style.marginTop="8px";target.appendChild(pre);
      target.appendChild(el("div","fa-code",data.config_path));
    }catch(error){target.textContent=error.message;}
  }


  var neuralState = {
    entries: [], entryId: null, analysis: null, optimization: null,
    keepLayers: new Set(), savedModel: null, busy: false
  };

  function buildNeuralPlayground() {
    var page = addPage(
      "neural-playground", "Neural Playground", "Forge Lab · architecture editor",
      "Inspect a local checkpoint's real tensor graph, choose transformer blocks, and save a new architecture as a loadable model."
    );
    if (!page || page.dataset.neuralBuilt) return;
    page.dataset.neuralBuilt = "1";

    var style = el("style");
    style.textContent = [
      ".np-toolbar{display:grid;grid-template-columns:minmax(220px,1fr) auto auto auto;gap:8px;align-items:end;margin:12px 0 14px}",
      ".np-control{display:grid;gap:5px;min-width:0}",
      ".np-control label,.np-setting{color:#758198;font-size:9px;font-weight:650}",
      ".np-control select,.np-name{width:100%;min-width:0;height:34px;padding:0 9px;border:1px solid #e5eaf2;border-radius:8px;background:#fff;color:#344158;font:10px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif}",
      ".np-setting{height:34px;display:flex;align-items:center;gap:6px;padding:0 9px;border-radius:8px;background:#f4f6fa;color:#596780;white-space:nowrap}",
      ".np-setting input{accent-color:#315ee8}",
      ".np-summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin:12px 0}",
      ".np-stat{min-width:0;padding:11px 12px;border-radius:10px;background:#fff;box-shadow:0 2px 12px rgba(27,43,75,.045)}",
      ".np-stat small{display:block;color:#8995aa;font-size:8px;font-weight:700;letter-spacing:.07em;text-transform:uppercase}",
      ".np-stat strong{display:block;margin-top:5px;color:#26344e;font-size:16px;letter-spacing:-.04em;overflow-wrap:anywhere}",
      ".np-stat span{display:block;margin-top:3px;color:#98a3b5;font-size:8px}",
      ".np-flow{display:flex;align-items:stretch;gap:5px;overflow-x:auto;padding:4px 1px 9px}",
      ".np-flow-node{min-width:94px;max-width:145px;flex:1;padding:9px;border-radius:9px;background:#f2f5fb;color:#465875;text-align:center}",
      ".np-flow-node.global{background:#eaf0ff;color:#3654a0}",
      ".np-flow-node strong{display:block;font-size:9px;line-height:1.3}",
      ".np-flow-node small{display:block;margin-top:4px;color:#8998b6;font-size:8px}",
      ".np-flow-arrow{align-self:center;flex:none;color:#a3afc4;font-size:13px}",
      ".np-layer-tools{display:flex;align-items:center;justify-content:space-between;gap:10px;margin:4px 0 10px;color:#8793a8;font-size:9px}",
      ".np-layer-list{display:grid;gap:6px}",
      ".np-layer{display:grid;grid-template-columns:auto minmax(0,1fr) auto;align-items:start;gap:9px;padding:10px 11px;border-radius:9px;background:#f7f8fb}",
      ".np-layer input{margin:2px 0 0;accent-color:#315ee8}",
      ".np-layer-copy{min-width:0}",
      ".np-layer-copy strong{display:block;color:#3a4963;font-size:10px}",
      ".np-layer-copy small{display:block;margin-top:3px;color:#96a1b3;font-size:8.5px;line-height:1.45}",
      ".np-layer-meta{color:#60708c;text-align:right;font:9px ui-monospace,monospace;white-space:nowrap}",
      ".np-components{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px}",
      ".np-component{padding:3px 6px;border-radius:5px;background:#edf2fb;color:#647795;font-size:8px}",
      ".np-layer details{grid-column:2/-1;margin-top:1px}",
      ".np-layer summary{color:#667794;font-size:8.5px;cursor:pointer}",
      ".np-tensor-list{display:grid;gap:4px;margin-top:7px}",
      ".np-tensor{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:8px;padding:6px 7px;border-radius:6px;background:#fff}",
      ".np-tensor code{min-width:0;color:#68758d;font-size:8px;overflow-wrap:anywhere}",
      ".np-tensor span{color:#9aa5b7;font:8px ui-monospace,monospace;white-space:nowrap}",
      ".np-note{padding:10px 11px;border-radius:8px;background:#f2f5fb;color:#758198;font-size:9px;line-height:1.55}",
      ".np-optimizer{display:grid;gap:6px;margin-top:9px}",
      ".np-suggestion{display:flex;justify-content:space-between;gap:12px;padding:8px 10px;border-radius:8px;background:#f1f5ff;color:#54688f;font-size:9px}",
      ".np-suggestion strong{color:#315ee8}",
      ".np-actions{display:flex;gap:7px;flex-wrap:wrap;align-items:center}",
      ".np-error{color:#b84a42;font-size:9px;white-space:pre-wrap;margin-top:8px}",
      ".np-success{color:#397653;font-size:9px;white-space:pre-wrap;margin-top:8px}",
      ".np-save-row{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:8px;align-items:end}",
      ".np-empty{padding:18px 12px;text-align:center;color:#929db0;font-size:9px;background:#fafbfe;border-radius:8px}",
      "@media(max-width:820px){.np-toolbar{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.np-summary{grid-template-columns:repeat(2,minmax(0,1fr))}}",
      "@media(max-width:560px){.np-toolbar{grid-template-columns:1fr}.np-save-row{grid-template-columns:1fr}.np-layer{grid-template-columns:auto minmax(0,1fr)}.np-layer-meta{grid-column:2;text-align:left}.np-layer details{grid-column:2}}"
    ].join("\n");
    document.head.appendChild(style);

    var toolbar = el("div", "np-toolbar");
    var modelSelect = el("select", "np-control");
    modelSelect.id = "npModelSelect";
    var modelWrap = el("div", "np-control");
    modelWrap.append(el("label", "", "LOCAL MODEL"), modelSelect);
    var autoAnalyze = el("input"); autoAnalyze.type = "checkbox"; autoAnalyze.id = "npAutoAnalyze";
    autoAnalyze.checked = safeLocalStorage("forge.neural.autoAnalyze") !== "0";
    var analyzeLabel = el("label", "np-setting"); analyzeLabel.append(autoAnalyze, document.createTextNode("Auto analyze"));
    var autoOptimize = el("input"); autoOptimize.type = "checkbox"; autoOptimize.id = "npAutoOptimize";
    autoOptimize.checked = safeLocalStorage("forge.neural.autoOptimize") === "1";
    var optimizeLabel = el("label", "np-setting"); optimizeLabel.append(autoOptimize, document.createTextNode("Auto optimize"));
    var refresh = btn("Refresh models", loadNeuralModels);
    toolbar.append(modelWrap, analyzeLabel, optimizeLabel, refresh);
    page.appendChild(toolbar);

    var actions = el("div", "np-actions");
    var analyze = btn("Analyze network", analyzeNeuralModel, true); analyze.id = "npAnalyzeButton";
    var optimize = btn("Find optimization candidates", optimizeNeuralModel); optimize.id = "npOptimizeButton";
    actions.append(analyze, optimize); page.appendChild(actions);

    var summary = card(page, "Loaded network", "Facts read from the checkpoint configuration and Safetensors tensor headers.");
    summary.id = "npSummary";
    summary.appendChild(el("div", "np-empty", "Choose a cached model to inspect its network."));

    var graph = card(page, "Network graph", "Global modules and transformer blocks in forward order.");
    var graphArea = el("div", "np-flow"); graphArea.id = "npGraph";
    graphArea.appendChild(el("div", "np-empty", "Run Auto analyze to map the model."));
    graph.appendChild(graphArea);

    var editor = card(page, "Transformer block editor", "Uncheck blocks to remove them. Remaining blocks are reindexed in the saved checkpoint.");
    var layerTools = el("div", "np-layer-tools");
    var layerCount = el("span", "", "No architecture loaded"); layerCount.id = "npLayerCount";
    var toolButtons = el("div", "np-actions");
    var selectAll = btn("Keep all", function(){ resetNeuralSelection(true); });
    var clearInterior = btn("Remove suggested blocks", applyNeuralSuggestions);
    toolButtons.append(selectAll, clearInterior); layerTools.append(layerCount, toolButtons);
    editor.appendChild(layerTools);
    var layerList = el("div", "np-layer-list"); layerList.id = "npLayerList";
    layerList.appendChild(el("div", "np-empty", "Layer controls appear after analysis."));
    editor.appendChild(layerList);

    var optimizer = card(page, "Optimization analysis", "Weight-space similarity is a heuristic, not a claim about neuron-level semantics or measured task quality.");
    optimizer.appendChild(el("div", "np-note", "Auto optimize compares corresponding weight projections in adjacent transformer blocks. It only proposes candidates; you decide which blocks to remove."));
    var optimizerResults = el("div", "np-optimizer"); optimizerResults.id = "npOptimizerResults";
    optimizerResults.appendChild(el("div", "np-empty", "No optimization analysis has been run."));
    optimizer.appendChild(optimizerResults);

    var save = card(page, "Save architecture as a model", "Writes a separate checkpoint with the selected transformer blocks and updated architecture config. The source model is never modified.");
    var saveRow = el("div", "np-save-row");
    var name = el("input", "np-name"); name.id = "npModelName"; name.placeholder = "Name for optimized model";
    field(saveRow, "MODEL NAME", name);
    var saveButton = btn("Save new model", saveNeuralArchitecture, true); saveButton.id = "npSaveButton";
    saveRow.appendChild(saveButton); save.appendChild(saveRow);
    var saveActions = el("div", "np-actions"); saveActions.id = "npSaveActions"; save.appendChild(saveActions);
    var status = el("div", ""); status.id = "npStatus"; save.appendChild(status);

    modelSelect.addEventListener("change", function(){
      neuralState.entryId = modelSelect.value || null;
      neuralState.analysis = null; neuralState.optimization = null; neuralState.savedModel = null;
      renderNeuralEmpty("Model selected. Analyze to inspect its actual structure.");
      if (autoAnalyze.checked) analyzeNeuralModel();
    });
    autoAnalyze.addEventListener("change", function(){
      storeNeuralSettings();
      if (autoAnalyze.checked && neuralState.entryId) analyzeNeuralModel();
    });
    autoOptimize.addEventListener("change", function(){
      storeNeuralSettings();
      if (autoOptimize.checked && neuralState.analysis) optimizeNeuralModel();
    });
    loadNeuralModels();
  }

  function safeLocalStorage(key) {
    try { return localStorage.getItem(key); } catch (_) { return null; }
  }
  function storeNeuralSettings() {
    try {
      localStorage.setItem("forge.neural.autoAnalyze", $("#npAutoAnalyze") && $("#npAutoAnalyze").checked ? "1" : "0");
      localStorage.setItem("forge.neural.autoOptimize", $("#npAutoOptimize") && $("#npAutoOptimize").checked ? "1" : "0");
    } catch (_) {}
  }
  function renderNeuralEmpty(message) {
    ["npSummary","npGraph","npLayerList","npOptimizerResults"].forEach(function(id){
      var node=$("#"+id); if(node)node.replaceChildren(el("div","np-empty",message));
    });
    var count=$("#npLayerCount"); if(count)count.textContent="No architecture loaded";
  }
  async function loadNeuralModels() {
    var select=$("#npModelSelect"); if(!select)return;
    select.replaceChildren();
    try {
      var data=await api("/api/lab/neural/models");
      neuralState.entries=data.models||[];
      if(!neuralState.entries.length){
        var empty=document.createElement("option");empty.value="";empty.textContent="No local full checkpoints found";select.appendChild(empty);
        renderNeuralEmpty("Download a model or export a full checkpoint first. Unfused adapters are not eligible for structural editing.");
        return;
      }
      neuralState.entries.forEach(function(item){
        var option=document.createElement("option");option.value=item.id;
        option.textContent=(item.title||item.model)+" · "+(item.model_type||item.kind||"model");
        select.appendChild(option);
      });
      if(!neuralState.entryId || !neuralState.entries.some(function(item){return item.id===neuralState.entryId;})){
        neuralState.entryId=neuralState.entries[0].id;
      }
      select.value=neuralState.entryId;
      if($("#npAutoAnalyze").checked)await analyzeNeuralModel();
      else renderNeuralEmpty("Select Analyze network to inspect this model.");
    } catch(error) { renderNeuralEmpty(error.message||"Could not load the local model registry."); }
  }

  async function analyzeNeuralModel() {
    if(!neuralState.entryId || neuralState.busy)return;
    neuralState.busy=true;
    var status=$("#npStatus"); if(status)status.textContent="Reading Safetensors headers and mapping modules…";
    try {
      var data=await api("/api/lab/neural/"+encodeURIComponent(neuralState.entryId));
      neuralState.analysis=data;
      neuralState.keepLayers=new Set(data.layers.map(function(layer){return layer.index;}));
      neuralState.optimization=null;neuralState.savedModel=null;
      renderNeuralAnalysis();
      if($("#npAutoOptimize").checked)await optimizeNeuralModel();
      if(status)status.textContent="Analysis complete · "+data.layers.length+" transformer blocks mapped.";
    } catch(error) { if(status)status.textContent=error.message||"Network analysis failed."; }
    finally { neuralState.busy=false; }
  }

  function renderNeuralAnalysis() {
    var data=neuralState.analysis;if(!data)return;
    var summary=$("#npSummary");summary.replaceChildren();
    var statGrid=el("div","np-summary");
    [
      ["PARAMETERS",Number(data.total_parameters||0).toLocaleString(),"Actual tensor-shape count"],
      ["DEPTH",String(data.layer_count),"Transformer blocks"],
      ["HIDDEN SIZE",String(data.architecture.hidden_size||"—"),"Model width"],
      ["WEIGHT SHARDS",String(data.weight_file_count),"Safetensors files"]
    ].forEach(function(item){
      var box=el("div","np-stat");box.append(el("small","",item[0]),el("strong","",item[1]),el("span","",item[2]));statGrid.appendChild(box);
    });
    var meta=el("div","np-note");
    meta.textContent=(data.architecture.model_type||"unknown architecture")+" · "+(data.architecture.architectures||[]).join(", ")+" · "+(data.analysis_method||"");
    summary.append(statGrid,meta);

    var graph=$("#npGraph");graph.replaceChildren();
    var graphNodes=(data.global_nodes||[]).concat(data.layers||[]);
    graphNodes.forEach(function(item,index){
      if(index)graph.appendChild(el("span","np-flow-arrow","→"));
      var node=el("div","np-flow-node"+(item.kind==="global"?" global":""));
      node.append(el("strong","",item.label),el("small","",Number(item.parameter_count||0).toLocaleString()+" params"));
      graph.appendChild(node);
    });
    renderNeuralLayers();
    renderNeuralOptimization();
  }

  function renderNeuralLayers() {
    var data=neuralState.analysis;if(!data)return;
    var list=$("#npLayerList");list.replaceChildren();
    (data.layers||[]).forEach(function(layer){
      var row=el("div","np-layer");
      var keep=document.createElement("input");keep.type="checkbox";keep.checked=neuralState.keepLayers.has(layer.index);
      keep.setAttribute("aria-label","Keep transformer block "+(layer.index+1));
      keep.addEventListener("change",function(){
        if(keep.checked)neuralState.keepLayers.add(layer.index);else neuralState.keepLayers.delete(layer.index);
        neuralState.savedModel=null;updateNeuralKeepCount();
      });
      var copy=el("div","np-layer-copy");
      copy.append(el("strong","",layer.label),el("small","",layer.description));
      var components=el("div","np-components");
      (layer.components||[]).forEach(function(component){
        components.appendChild(el("span","np-component",component.label+" · "+Number(component.tensor_count||0)+" tensors"));
      });
      copy.appendChild(components);
      var meta=el("div","np-layer-meta",Number(layer.parameter_count||0).toLocaleString()+" params");
      row.append(keep,copy,meta);
      var details=document.createElement("details");var summary=document.createElement("summary");
      summary.textContent=(layer.tensors||[]).length+" mapped weight tensors · inspect roles and dimensions";
      var tensors=el("div","np-tensor-list");
      (layer.tensors||[]).slice(0,200).forEach(function(tensor){
        var line=el("div","np-tensor");
        line.append(el("code","",tensor.name+" · "+tensor.description),el("span","",tensor.shape.join("×")+" · "+tensor.dtype));
        tensors.appendChild(line);
      });
      if((layer.tensors||[]).length>200)tensors.appendChild(el("div","np-note","Only the first 200 tensor rows are shown in the editor."));
      details.append(summary,tensors);row.appendChild(details);list.appendChild(row);
    });
    updateNeuralKeepCount();
  }

  function updateNeuralKeepCount() {
    var data=neuralState.analysis;if(!data)return;
    var count=$("#npLayerCount");
    if(count){
      var removed=data.layer_count-neuralState.keepLayers.size;
      count.textContent=neuralState.keepLayers.size+" / "+data.layer_count+" retained · "+removed+" to remove";
    }
  }

  async function optimizeNeuralModel() {
    if(!neuralState.entryId || !neuralState.analysis)return;
    var button=$("#npOptimizeButton");if(button)button.disabled=true;
    var status=$("#npStatus");if(status)status.textContent="Comparing sampled weight projections across adjacent blocks…";
    try {
      var result=await post("/api/lab/neural/"+encodeURIComponent(neuralState.entryId)+"/optimize",{});
      neuralState.optimization=result;
      if($("#npAutoOptimize").checked){
        var remove=new Set(result.candidate_removals||[]);
        if(remove.size){
          (neuralState.analysis.layers||[]).forEach(function(layer){
            if(remove.has(layer.index))neuralState.keepLayers.delete(layer.index);
          });
          renderNeuralLayers();
        }
      }
      renderNeuralOptimization();
      if(status)status.textContent=result.message||"Optimization analysis complete.";
    } catch(error) { if(status)status.textContent=error.message||"Optimization analysis failed."; }
    finally { if(button)button.disabled=false; }
  }

  function applyNeuralSuggestions() {
    if(!neuralState.optimization || !neuralState.analysis)return;
    var remove=new Set(neuralState.optimization.candidate_removals||[]);
    (neuralState.analysis.layers||[]).forEach(function(layer){
      if(remove.has(layer.index))neuralState.keepLayers.delete(layer.index);
    });
    renderNeuralLayers();
  }

  function resetNeuralSelection(keepAll) {
    if(!neuralState.analysis)return;
    if(keepAll)neuralState.keepLayers=new Set(neuralState.analysis.layers.map(function(layer){return layer.index;}));
    renderNeuralLayers();
  }

  function renderNeuralOptimization() {
    var target=$("#npOptimizerResults");if(!target)return;target.replaceChildren();
    var result=neuralState.optimization;
    if(!result){target.appendChild(el("div","np-empty","Run Find optimization candidates to compare adjacent blocks."));return;}
    target.appendChild(el("div","np-note",result.method+" "+(result.limitation||"")));
    if(!(result.suggestions||[]).length){
      target.appendChild(el("div","np-empty",result.message||"No high-similarity candidates were found."));
      return;
    }
    (result.suggestions||[]).forEach(function(item){
      var row=el("div","np-suggestion");
      row.append(el("span","",item.reason),el("strong","", "Block "+(item.layer+1)+" · "+(item.redundancy_score*100).toFixed(1)+"%"));
      target.appendChild(row);
    });
    target.appendChild(el("div","np-note","Auto optimize selected the proposed blocks for removal. Review the selection before saving; weight similarity does not prove functional redundancy."));
  }

  async function saveNeuralArchitecture() {
    if(!neuralState.entryId || !neuralState.analysis)return;
    var name=$("#npModelName").value.trim();
    if(name.length<2){toast("Enter a model name with at least two characters.","warning");return;}
    var keep=Array.from(neuralState.keepLayers).sort(function(a,b){return a-b;});
    if(!keep.length){toast("Keep at least one transformer block.","warning");return;}
    if(keep.length===neuralState.analysis.layer_count){toast("Remove at least one block to save a changed architecture.","warning");return;}
    var button=$("#npSaveButton");button.disabled=true;button.textContent="Writing checkpoint…";
    var status=$("#npStatus");status.textContent="Copying retained tensors and reindexing the model config…";
    $("#npSaveActions").replaceChildren();
    try {
      var result=await post("/api/lab/neural/"+encodeURIComponent(neuralState.entryId)+"/save",{name:name,keep_layers:keep});
      neuralState.savedModel=result;
      status.className="np-success";
      status.textContent="Saved "+result.name+" · "+result.new_layer_count+" blocks · "+Number(result.total_parameters-result.approximate_removed_parameters).toLocaleString()+" estimated retained parameters.";
      var openExport=btn("Open in Export",function(){
        if($("#exportSource"))$("#exportSource").value="base_model";
        if($("#exportModel"))$("#exportModel").value=result.model_path;
        if(typeof window.go==="function")window.go("export");
      },true);
      var useChat=btn("Use in Chat",function(){
        if($("#chatModel"))$("#chatModel").value=result.model_path;
        if($("#chatRuntime"))$("#chatRuntime").value="mlx";
        if(typeof window.go==="function")window.go("run");
      });
      $("#npSaveActions").append(openExport,useChat);
      await loadNeuralModels();
      window.dispatchEvent(new CustomEvent("forge-lab-refresh"));
      toast("New architecture checkpoint saved to the model registry.","success");
    } catch(error) {
      status.className="np-error";status.textContent=error.message||"Could not save the architecture.";
    } finally { button.disabled=false;button.textContent="Save new model"; }
  }

  function init() {
    buildPlayground();buildSystemPage();buildCustomBenchmarks();addModelInspector();buildNeuralPlayground();
    loadAdvancedData();
    var pages=$$(".page");
    var observer=new MutationObserver(function(){
      if($("#page-system.active")){loadDiagnostics();loadStorage();loadQuantization();loadInsights();}
      if($("#page-playground.active"))loadAdvancedData();
      if($("#page-experiments.active"))loadCustomBenchmarks();
    });
    pages.forEach(function(page){observer.observe(page,{attributes:true,attributeFilter:["class"]});});
    window.addEventListener("forge-lab-refresh",function(){loadExperimentsSafe();loadCustomBenchmarks().catch(function(){});});
    function loadExperimentsSafe(){if(window.fetch)api("/api/lab/experiments").then(function(d){advanced.experiments=d.experiments||[];}).catch(function(){});}

  }
  if(document.readyState==="loading")document.addEventListener("DOMContentLoaded",init);
  else init();
})();
# Forge by Foundation

Forge is a local-first model workspace for the Prepare → Train → Run → Evaluate → Export workflow. It fine-tunes models with MLX-LM on Apple silicon, runs full-screen local or remote chat, evaluates public benchmarks, and converts pretrained checkpoints directly—training in Forge is optional.

## Start Forge

### Option 1: npm (full app)

Requires Node.js 18+ and Python 3.11+ with `lzma` support. Run these commands from the repository folder:

```sh
npm install
npm run setup:python
npm run forge
```

Open `http://127.0.0.1:8765`. `npm run setup:python` creates a project-local `.venv` and installs Forge's Python packages there, so system-managed Python installations stay untouched. Both npm commands use that environment. They check for Python 3.11+ with `lzma` support; set `PYTHON` to a specific base interpreter path before setup if needed. MLX training requires an Apple silicon Mac.

### Option 2: npm (static UI preview)

Requires Node.js 18+. Run `npm install` then `npm start`, and open `http://127.0.0.1:4173`. This serves the interface only; training, chat, datasets, evaluation, exports, and updates need the Python backend.

You can also open `index.html` directly in a browser. The page and Foundation mark can be viewed from disk, but browser security and the missing backend mean live Forge actions will not work in direct-file mode.

### Option 3: macOS launcher


On an Apple silicon Mac with Python 3.11 or later, double-click `run_forge.command`. The first start creates a local Python environment and installs the app dependencies. Forge opens at `http://127.0.0.1:8765`.

You can also start it from Terminal:

```sh
cd /path/to/outputs
chmod +x run_forge.command
./run_forge.command
```

Forge binds to localhost. The browser UI talks to the local Python API; datasets, adapters, exports, and job logs are stored under `forge-data/` beside the app.

## What works

- Import JSONL/NDJSON/JSON, CSV/TSV, Parquet, Arrow IPC, and Feather, including gzip-compressed JSONL/NDJSON/JSON/CSV/TSV/text. Common SFT schemas normalize automatically: OpenAI `messages`, ShareGPT `conversations` (`human`/`gpt` roles), Alpaca/Dolly `instruction` + `input/context` + `output/response`, prompt/completion, question/answer, and plain text.
- Import source documents as raw-text CPT corpora: TXT, Markdown, reStructuredText, HTML, XML, RTF, selectable-text PDF, DOCX, PPTX, ODT, and EPUB. PDF extraction uses pypdf; scanned/image-only PDFs need OCR before import. Documents are not converted into synthetic SFT question/answer pairs.
- ZIP vision bundles continue to use a JSONL file plus referenced image assets. Preference records containing `chosen`/`rejected` are identified and rejected clearly because the current trainers support SFT and CPT, not DPO/preference optimization.
- Start real LoRA, DoRA, or full fine-tuning through `mlx_lm.lora`; resume training from a saved adapter checkpoint.
- Fine-tune Ministral 3 3B Base on Apple silicon through MLX-VLM SFT. Forge detects the `Mistral3ForConditionalGeneration` architecture and routes it to the published MLX-native BF16 conversion `mlx-community/Ministral-3-3B-Base-2512-bf16`; it does not pass the original Transformers/PyTorch checkpoint to `mlx-lm`. The first run downloads the community MLX conversion if it is not already cached; retain the original Mistral checkpoint for provenance.
- Train reasoning-capable models with reasoning-aware SFT, preserving inline `<think>` spans, structured `reasoning_content` fields, and assistant analysis channels when the model's chat template supports them. Optional Low/Medium/High/Ultra emphasis uses bounded rebalancing of reasoning-rich examples; Preserve is the default.
- Start real LoRA fine-tuning on an NVIDIA cloud machine over SSH/SCP. The remote worker uses PyTorch, Transformers, Datasets, and PEFT, streams its logs back, and copies the finished adapter into the local Forge workspace.
- Stream subprocess logs, reported iteration/loss/token speed, and real host CPU, host memory, and Forge process readings into the live system monitor. NVIDIA GPU utilization and VRAM are queried from the remote worker; MLX GPU utilization is reported as unavailable rather than estimated.
- Pause, resume, and stop active local runs; remote NVIDIA jobs receive matching process signals over SSH.
- Run real local inference with one of four engines (see below), with an optional Forge adapter where the engine supports it.
- Control maximum output tokens, temperature, top-p, repetition penalty, system prompt, model, runtime, and fine-tuned adapter in the full-screen Run chat. Select Auto/Low/Medium/High/Ultra reasoning effort when the model template or endpoint supports it.
- Evaluate models on ARC-Challenge, ARC-Easy, HellaSwag, GSM8K, MMLU, MMLU-Pro, Winogrande, TruthfulQA (MC1), GPQA Diamond, HumanEval, ChartQA, BoolQ, and BBH reasoning tasks. Evaluation runs through Forge's built-in runner using local MLX, Transformers, Ollama, or an OpenAI-compatible endpoint with greedy (temperature 0) decoding. The standard benchmark dependency is the Hugging Face `datasets` package, installed with Forge's Python requirements. Each run reports accuracy with a 95% Wilson interval, error and unparsed counts, per-subject results for MMLU, and a `predictions.jsonl` file per item. Two runs of the same benchmark can be compared as paired samples with an exact McNemar p-value (`GET /api/evaluations/compare`). Results and progress are stored under `forge-data/evaluations/`.
- Evaluate coding with HumanEval, MBPP, BigCodeBench, and LiveCodeBench. BigCodeBench uses Forge's local unit-test runner for tasks whose declared dependencies fit its standard-library allowlist. LiveCodeBench uses the `bzantium/livecodebench` schema-compatible mirror and the `v6` incremental release (175 newest contest tasks), then scores the supported Python stdin/stdout subset against its test cases. Forge labels this as a Forge subset score, not the full official LiveCodeBench score. These code runners use resource-limited local subprocesses, not hardened container sandboxes; do not treat them as safe boundaries for hostile code. SWE-bench Lite, Verified, and Full remain visible as unavailable because their official grading requires building and testing repository-specific environments; Forge does not present a lightweight substitute as an official SWE-bench score.
- Chat and evaluate with four engines:
  - **MLX** (this Mac, Apple silicon): MLX-LM with MLX adapters.
  - **Transformers** (PyTorch on CUDA, Apple MPS, or CPU): PEFT adapters only.
  - **Ollama** (a local or LAN Ollama server, default `http://127.0.0.1:11434`).
  - **OpenAI-compatible** endpoints: OpenAI, vLLM, llama.cpp, LM Studio.
- **Test connection** checks a cloud or server endpoint: it lists the models, confirms your model is present, and sends a one-word test reply with timing. Keys are never echoed back.
- Remote calls retry rate limits and server errors with backoff and report failures with the endpoint and status code.
- Fuse adapters into standard MLX model folders, export GGUF where the base model type is supported by MLX-LM, or push to a Hugging Face repository.
- Convert a pretrained Hugging Face model without training: select **Export → Base model · no training**, enter a Hub model ID or choose a cached/local model, then export directly to MLX, GGUF (supported architectures), Hugging Face, or Forge Ternary. Hub models are downloaded automatically and conversion starts when the download completes. Optional 4-bit quantization is available for MLX and Hugging Face outputs.
- Create an experimental **Forge Ternary** export from either a pretrained base checkpoint or a locally fused CPT/LoRA model. It packs eligible matrices as 2-bit ternary codes with FP16 group scales and preserves embeddings/output heads by default.

The first MLX use may download model weights. Forge validates that cached snapshots contain non-empty model weights and every shard referenced by a safetensors index before listing them as ready; interrupted/config-only snapshots remain eligible for cache cleanup. Hugging Face upload requires a write token. GGUF export is limited by MLX-LM support for the base model architecture. Forge Ternary is a custom storage artifact, not a standard MLX-LM or Transformers checkpoint; direct ternary inference is not available yet. Keep the original checkpoint and benchmark the compressed artifact before relying on it. Native Metal GPU utilization is not exposed by MLX to this app, so Forge shows measured host/process CPU and memory and clearly labels GPU utilization as unavailable.

For SSH cloud training, choose **Remote GPU · SSH / CUDA** under Train → Compute target. Set up SSH key access from this Mac, enter the host and working directory, then use **Prepare GPU worker**. Forge creates a virtual environment that reuses the remote host's CUDA PyTorch and installs Transformers, Datasets, PEFT, and Accelerate. Then start training; Forge transfers the validated dataset and worker, streams logs, and copies the adapter back.


## Forge Lab workspaces

Forge includes a local model registry for base models, adapters, and exports, with editable notes/tags, generated model cards, dataset lineage, and checkpoint inventory. Dataset Lab profiles schema coverage and hygiene, compares sampled overlap, creates deduplicated copies, and builds weighted text dataset mixes without rewriting source uploads. Experiment history supports annotations and a score leaderboard; user-defined exact-match benchmarks can be saved and run through the selected local or connected model runtime. Storage, environment diagnostics, and ternary artifact reports are available through the Forge Lab API.

Dataset quality scores are transparent hygiene heuristics based on sampled exact duplicates, empty rows, and short examples. Dataset overlap is sample-based for performance. The weighted mixer uses deterministic smooth weighted round-robin selection and may repeat rows from a smaller high-weight source; vision ZIP bundles are intentionally excluded so their image references cannot be broken.

Forge Advanced adds side-by-side model inference with browser-measured latency and approximate word throughput, custom benchmark authoring and exact-match execution, cached model architecture inspection, model metadata comparison, ternary export quality/tensor summaries, storage management with explicit evaluation deletion, environment diagnostics, and an optional model-backed Forge Intelligence assistant. The assistant receives only the workspace summary presented in its request; the chosen runtime and credentials remain request-scoped.

## Reasoning preservation and effort controls

Forge separates **training-data preservation** from **inference-time reasoning effort**.

### Training

- The default **Preserve** emphasis leaves the original training mix unchanged. Forge recognizes inline `<think>` / `<thinking>` spans, assistant `reasoning_content` / `analysis` / `reasoning` / `thinking` fields, and assistant analysis/reasoning channels.
- **Low / Medium / High / Ultra** optionally rebalance only the SFT training split by repeating reasoning-rich examples. The targets are approximate (20%, 35%, 50%, and 65%); per-example repetition is capped, and Forge records the achieved share. Small datasets may not reach the target, and aggressive emphasis can overfit.
- Validation examples are split before rebalancing and are never duplicated. Uploaded datasets are never rewritten. For prompt/completion and Q+A data with top-level reasoning fields, Forge creates a run-specific chat-message copy so the assistant template can see the reasoning field.
- Forge does not convert every model family into generic `<think>` tags. The model's tokenizer/chat template must know how to render its structured reasoning fields. On remote Transformers training, Forge stops rather than silently dropping structured reasoning when the template does not declare a compatible field.
- Reasoning emphasis only samples rows that include both a reasoning trace and a final assistant answer. Analysis-only examples are counted for diagnostics but are not repeated.
- Reasoning-aware SFT requires explicit reasoning examples. CPT remains raw-sequence training; it does not preserve assistant-vs-final-answer boundaries, so reasoning emphasis is disabled for CPT. A common workflow is CPT for domain knowledge, followed by reasoning-aware SFT for answer structure.

### Inference

- **Auto** leaves the model's default behavior unchanged.
- On a template exposing `reasoning_effort`, Forge passes Low/Medium/High; Ultra maps to High for templates with that three-level scale.
- On templates exposing only `enable_thinking`, Low disables thinking and Medium/High/Ultra enable it. Those higher settings are not distinct effort levels in that template.
- Unsupported templates keep their defaults and report that no override was applied. OpenAI-compatible endpoints receive a `reasoning_effort` field when a non-Auto setting is selected; the endpoint must support that extension. The generic Ollama API has no universal effort field, so Forge leaves Ollama defaults unchanged.
- Reasoning effort is a request-time control, not a guarantee of more accurate reasoning. Use benchmark comparisons and task-specific checks to assess quality.


## Forge Ternary export (experimental v2)

The recommended workflow is **CPT/SFT → fuse → Forge Ternary export**. Compression happens after training; it does not alter the original training checkpoint.

On the Export page, choose **Ternary Quantization**:

- **Group size:** 64, 128, or 256 weights per shared FP16 scale.
- **Threshold calibration:** Auto (default) searches a deterministic threshold grid independently for each group and selects the lowest reconstruction-MSE candidate. Fixed mode uses the manual threshold factor for controlled experiments.
- **Preserve embeddings/output head and vision/image layers:** enabled by default. Norms, biases, and non-matrix tensors are always preserved.

The exporter reads safetensors one tensor at a time and appends results to a single binary payload, `weights.forgebin`. It avoids building a second in-memory copy of an entire source shard. Four 2-bit ternary codes are packed per byte; scales are FP16. The `forge_ternary.json` manifest records tensor offsets, shapes, dtypes, source quantization metadata, selected thresholds, sparsity, MSE, relative RMSE, cosine similarity, and storage savings. Source tensors which are not ternarized are copied losslessly into the payload.

The per-group auto-calibration objective is local weight reconstruction error, **not end-to-end language-model quality**. Lower weight MSE does not guarantee better perplexity or benchmark scores. Preserve the original model and compare model outputs and task benchmarks before selecting a quantization configuration.

**Compatibility limitation:** Forge Ternary v2 is a Forge-specific storage artifact, not a standard MLX-LM or Transformers checkpoint. Stock runtimes cannot load it for inference yet; a native ternary kernel/loader is still required. The benchmark runner cannot score the artifact directly until that runtime exists. Keep the fused source checkpoint.

This is post-training quantization (PTQ), not ternary-aware CPT or quantization-aware training (QAT). It does not update model weights or train the model to compensate for ternary error.
## Continued pretraining (CPT) on this Mac

CPT teaches a base model a new domain, vocabulary, or code style from raw text, before any instruction tuning. In Forge, choose **CPT · continued pretraining** on the Train page:

- **Dataset:** text, chat, prompt/completion, or Q+A — JSONL rows with a `text` field, `messages` with user/assistant roles, `prompt` + `completion`, or `user` + `assistant`. Chat, prompt/completion, and Q+A rows are converted to plain text first (question and answer together as one document), so loss covers the whole document. SFT is still the right mode for teaching answering behaviour, where loss is masked to the answer.
- **Compute:** local Apple MLX only. Remote CUDA training stays SFT LoRA only.
- **Loss:** on the full text sequence, with no chat template and no prompt masking. The training context window is selectable on the Train page: 512, 1K, 2K, 4K, 8K, 16K, 32K, 64K, 128K, 200K, 500K, or 1M tokens (1K by default for CPT). Smaller windows use substantially less memory.
- **Method and learning rate:** LoRA, DoRA, or full fine-tuning. For full CPT, Forge requires a learning rate of at most 0.00005 — higher rates are the fastest way to catastrophically forget the base model. All CPT runs force a micro-batch of one and enable `--grad-checkpoint` automatically, including LoRA and DoRA, trading compute for activation memory. The memory-efficient loss uses 64-token chunks by default; reduce `FORGE_CPT_LOSS_CHUNK` further if logits still create memory pressure. Mix in general-domain text if you can, to reduce forgetting.
- **Text preparation:** TXT uploads are treated as a raw-text corpus rather than one example per physical line. For the common no-validation-split CPT workflow, Forge streams JSONL source rows into the run-specific text dataset rather than holding all source rows and chunks in server RAM. Chat, prompt/completion, and Q+A rows are rendered as text first. Approximate character windows are followed by a tokenizer-exact streaming refit in `cpt_train.py`; only the run-local copy changes, and the source upload is untouched. A validation split still needs a shuffled in-memory split before materialization.
- **Loss:** Forge deliberately does *not* pass `--mask-prompt` for CPT. That flag restricts loss to a response, which CPT text rows do not have; passing it would train on almost nothing.
- **Workflow after CPT:** run SFT on instruction data, then evaluate, then export. A CPT adapter alone is not expected to chat well.

CPT training runs through `cpt_train.py`, which wraps mlx-lm's `lora` trainer with token-exact streaming data preparation and the chunked CPT loss in `cpt_loss.py`. Before the trainer starts, Forge loads the selected model tokenizer and checks every train/validation row against the exact `--max-seq-length`; oversized rows are split incrementally, and the verified row counts are logged. The RAM governor also samples available RAM before model loading and can lower the initial CPT context ceiling on a pressured machine, in addition to choosing a smaller logits chunk. If the tokenizer cannot load, a row is malformed/empty, or any row cannot be made to fit, the run stops before training rather than allowing mlx-lm to silently truncate source text. Preparation rewrites only the run-specific copy and uses an atomic file replacement. The chunked loss computes cross-entropy over token chunks, with each chunk's logits recomputed in the backward pass, so the full `[batch, seq, vocab]` logits tensor is never held in memory. If the selected model's LM-head layout cannot use this memory-efficient loss, CPT stops instead of falling back to the full-logits loss. Set `FORGE_CPT_LOSS_CHUNK` (default 64 tokens) to trade speed for memory. Smaller chunks reduce peak logits memory but may reduce throughput. Full fine-tuning explicitly targets all layers by default (MLX-LM otherwise defaults to the last 16). Validate a run on Apple silicon before relying on hardware-specific performance or memory behaviour.


## Reasoning models: <think> training and visible thinking

Reasoning models (Qwen3, DeepSeek-R1 style) put their chain of thought in a `<think>...</think>` block, then the final answer after it. Forge supports that end to end — yes, `<think>` is the bracket. Some datasets use `<thinking>...</thinking>` instead; Forge accepts both, and never rewrites either tag.

**Datasets:** upload chat JSONL whose assistant turns contain `<think>...</think>` blocks. Forge counts them on upload (dataset record shows `think_rows` and `think_blocks`, and the Train page validation banner reports them), and **rejects unclosed `<think>` blocks** — training on those teaches a model to never finish thinking, and inference would swallow the whole answer into the thinking pane.

**Training:** tick **Reasoning training** on the Train page. It requires a chat dataset with at least one `<think>` row (Forge rejects reasoning training on CPT text or think-free data, instead of silently running ordinary SFT). No special MLX flag is needed: the think block is part of the assistant response, so it gets loss like the rest of the answer, and the trained model learns to emit `<think>...</think>` before answering. Reasoning training works for local MLX and remote CUDA runs; the run record stores `reasoning_training`, `think_rows`, and `think_blocks`.

**Inference:** chat now streams tokens from `/api/chat/stream` (SSE) on all engines — MLX and Transformers via local streaming workers, OpenAI-compatible and Ollama via their native streams. While a model is thinking, its thought appears live in a collapsible **Thinking** pane; once `</think>` arrives, the pane closes and the answer streams below it. Untick **Show model thinking** in Run settings to show only the final answer. The non-streaming `/api/chat` response also returns `thinking` and `answer` alongside `response` for callers that need the split.

One tokenizer note: if a base model's tokenizer does not define `<think>` as a special token, it is tokenized as ordinary text pieces and still learned — it just is not a single token. Reasoning-capable bases (Qwen3, R1 distills) already define it. Real MLX streaming and reasoning training have not been run on Apple silicon in this change — verify on a Mac before relying on them, as with CPT.

## Vision models: images in datasets, training, and chat

**Datasets:** Forge accepts three vision shapes in chat JSONL, and they can be mixed with text-only rows:

- Content blocks (OpenAI style): user content as a list of `{"type": "text", "text": "..."}` and `{"type": "image_url", "image_url": {"url": "..."}}` blocks.
- Simple image blocks: `{"type": "image", "image": "images/cat.jpg"}`.
- Row images: `{"messages": [...], "images": ["images/cat.jpg"]}` — the MLX-VLM / Transformers convention.

Upload a **ZIP bundle** (`train.jsonl` + `images/`) so the image files are stored with the dataset — a plain JSONL upload can only reference URLs. Forge validates block shapes, rejects assistant turns that carry images (images belong in user turns), and rejects ZIP bundles whose image references do not resolve inside the bundle, with zip-slip protection (no absolute paths, no `..`, no symlinks). Dataset records show `vision_rows` and `image_refs`, and the Train page reports them.

**Training:** vision runs are SFT only (CPT is rejected for vision data). Before training, Forge normalizes rows to text messages plus an images list in a run-specific data folder — the shared dataset folder is never rewritten — copies local images in, and downloads http(s) image URLs (20 MB cap each). Data-URL images cannot be used for training; put the file in a ZIP bundle instead.

- **Local (this Mac):** `python -m mlx_vlm.train` with `--train-on-completions`, LoRA only in Forge, adapter written to the run's adapters folder. This needs `pip install "mlx-vlm[train]"` on the Mac — Forge checks for it and says so plainly if it is missing, instead of starting a run that cannot work.
- **Remote CUDA:** the Transformers worker loads an image-text model (`AutoModelForImageTextToText` + `AutoProcessor`, e.g. Qwen2-VL / Qwen2.5-VL), renders messages with the processor's chat template, and trains LoRA on the full sequence. Full-sequence loss is deliberate here: masking prompt tokens around image tokens is model-specific, and a wrong mask would silently train on nothing. Images travel to the worker as a tarball next to `train.jsonl`.

**Chat:** attach an image in the Run composer (up to 10 MB, previewed, removable). It works on every engine: OpenAI-compatible endpoints get image-url blocks, Ollama gets base64 images (uploaded files only — Ollama cannot take a URL), Transformers uses its processor, and MLX uses mlx-vlm with the image materialized to a temp file. Vision chat streams through `/api/chat/stream` like text chat, including the thinking pane for reasoning VLMs.

Not yet run on real hardware in this change: MLX-VLM training/inference and CUDA VLM training need a Mac with `mlx-vlm[train]` and a GPU host respectively — verify both before relying on them, as with CPT and reasoning training.

## Multiple datasets in one run

On the Train page, hold Cmd/Ctrl to select several datasets — they are combined in order into one run (a validation split shuffles the combined rows; CPT chunks the combined text). All datasets in an SFT run must share one format (chat, prompt/completion, or text); a mixed-format combination is rejected. CPT is the exception: it converts every row to plain text first, so mixed text/chat/prompt-completion/Q+A datasets can train together. For vision, each row's images resolve from the dataset that row came from, so two datasets can both have `images/cat.jpg` without clobbering each other — including across the train/valid split.

Dataset uploads have no size cap. JSONL, CSV, and ZIP uploads stream to disk in 1 MB chunks and are validated row by row, so a multi-gigabyte dataset never sits in server memory; the only practical limit is free disk on the Mac. (TXT is one document and JSON arrays are parsed whole, so those two formats are still bounded by memory at validation.) ZIP safety checks still apply: no symlinks, no absolute paths, no parent traversal, and image references must resolve inside the bundle.

## Training controls

The Train page now exposes, in addition to steps, batch size, learning rate, method, mode and max sequence length:

- **Save every** — checkpoint frequency in steps (mlx default 100 when blank).
- **Seed** — reproducible data order and training; blank means random.
- **Layers to fine-tune** — `-1` for all layers, or 1–128.
- **Steps per loss report** — default 10.
- **Gradient checkpointing** — slower, less memory; automatic for all CPT runs.
- **Validation split** — hold out 10% or 20% of the dataset as `valid.jsonl` in a run-specific data folder (the shared dataset folder is never modified), with **steps per validation** (default 200) and 25 validation batches. Validation split is local MLX only; remote CUDA training uses the full dataset.

New controls are passed through to the remote CUDA worker where they apply (save frequency, seed, max sequence length); validation split is rejected for remote runs instead of being silently ignored.

When a training run completes, Forge lists the exact number of model parameters — down to the single parameter, with thousands separators (for example `1,544,320,000`), never a rounded figure. The count is stored on the run record (`total_parameters`, with `base_parameters` and `adapter_parameters`) and shown in the Run output, the training monitors, the Fine-tuned models list, and the completion notification. LoRA and DoRA totals are base + adapter; a full fine-tune total is the base count, since its adapter file holds the full weights. The count is read from safetensors headers without loading weights; 4-bit and 8-bit MLX models are unpacked to their logical shape using the config's quantization bits/group size, so quantization never changes the count. Remote CUDA runs get their base count from the worker on the GPU host, which writes it next to the adapter it returns. If a count cannot be determined exactly — for example the base weights are not cached locally and no worker count came back — Forge says so plainly instead of estimating, and the completed status is unaffected.

## Notifications

Forge keeps the 50 most recent notifications in the browser (🔔), with unread counts, clear history, and an accessible toast queue so a burst of status updates does not overwrite the previous message. Training, evaluation, export, and model-cache changes are recorded; the model list refreshes every 15 seconds to detect first-use downloads. **Enable browser alerts** to receive a system notification for events while the tab is in the background. Browser storage is treated as optional: malformed, unavailable, or full storage will not break the rest of the app.

A training run posts a persistent "Training started" notification that stays pinned until the run finishes, fails, or is dismissed, updating in place with step, progress, and a remaining-time estimate (`eta_seconds` on the job, from the start time and current progress rate); a "Training halfway" notification fires once at 50%. Models can be downloaded from the Compute page with live progress ("Model downloading X%") through `POST /api/models/download` and `GET /api/downloads`, ending in a download-complete or failure notification. System alerts fire when the tab is hidden or the Forge window is not focused, replace themselves by tag (one live alert per job/download, closed when it finishes), and only re-fire download progress at 25% milestones. Gated models need a Hugging Face token available on the machine (environment or saved login); download progress is held in memory only, so a server restart clears in-flight entries.

## First-run setup and profile

The full Forge launcher now starts `forge_app.py`, which adds a guided three-step setup flow to the existing local API: detect hardware and choose a runtime, configure the default endpoint/model, then create your local profile. You can reopen **Profile & setup** from the floating control or select your sidebar profile to edit the display name, optional photo, email, Hugging Face username, endpoint/model defaults, and remote GPU SSH host. The wizard marks the detected runtime, shows system hardware/storage details, and validates the endpoint before saving. It can install a supported local runtime, but **automatic installation is unchecked by default** and must be explicitly selected.

If no local runtime is detected, you can select **OpenAI-compatible endpoint** and configure a remote inference URL. The profile contains configuration metadata only; it does not persist API keys or access tokens. Configure keys in Run settings for the current browser session. Your local profile is saved in `forge-data/profile.json`, and profile images are stored in `forge-data/avatar.bin`. Keep Forge bound to localhost; a local profile is not an authentication system and does not make this build safe for public multi-user hosting.

## Bug fixes in this change

- Starting training with no dataset selected now shows "Upload and select a dataset first" in the form instead of a cryptic "Invalid identifier" error from the server.
- Export jobs now survive a server restart: their record is written to `forge-data/exports/` and loaded by `/api/jobs`, instead of existing only in memory.
- When a training job finishes, the Run output no longer stays stuck on it if another job is live — the view switches to the live job.
- The dataset validation banner now follows the dataset selected in the Train form, not just the first dataset in the list.

## Project layout

```
server.py          FastAPI server: datasets, training, jobs, chat, evaluation, export
forge_app.py       Setup-enabled application entry point; injects the first-run wizard
deps.py            Dependency checks and approval-gated installs (MLX-LM, Docker, SWE-bench packages)
deps_notice.js     Dependency prompt shown before a run that needs something missing
training_ui.js     Method menu, advanced settings, live monitors, and AutoTrain on the Train and Prepare pages
setup.js           First-run wizard UI, profile editing, avatar upload, runtime install flow
setup_profile.py   System/runtime detection and local profile persistence
setup_api.py       FastAPI endpoints for setup/profile settings
setup_install.py   Explicit opt-in local runtime installer
setup_avatar.py    Local profile image storage and validation
benchmark_eval.py  Benchmark runner: loads datasets, generates, writes predictions and results
bench_scoring.py   Pure scoring: answer parsing, numeric canonicalization, Wilson and McNemar statistics
param_count.py     Exact parameter counts from safetensors headers (quantization-aware, no weight loading)
engines.py          Inference engines: MLX, Transformers, Ollama, OpenAI-compatible
local_chat.py       One-shot local chat worker (MLX or Transformers) in its own process
remote_train.py    CUDA LoRA worker copied to remote SSH GPU hosts
index.html         The Forge interface
package.json       npm scripts for Forge and static UI preview
static-server.mjs  Zero-dependency Node.js static file server
assets/            Static files (Foundation mark)
examples/          Sample training data in the chat format
tests/             Offline scorer, validation, engine, setup, and profile tests
run_forge.command  macOS launcher
requirements.txt   Python dependencies
```

Runtime data is written to `forge-data/` next to the app and is ignored by git.

## Run the tests

```sh
python3 -m unittest discover -s tests -v
```

## Troubleshooting

- **"built without lzma support"**: the launcher stops here because the Python interpreter lacks `lzma`, which `datasets` needs. Install a full Python with `brew install xz && brew reinstall python@3.11`, or use the python.org installer, then relaunch.
- **"Python 3.11 or later is required"**: install with `brew install python@3.11`.
- **Local training or chat says Metal is unavailable**: MLX only runs on Apple silicon macOS. Use the Remote GPU option or an OpenAI-compatible endpoint elsewhere.
- **Remote SSH errors**: test the connection with `ssh -o BatchMode=yes <host> nvidia-smi` in Terminal. Forge uses key-based login only.
- **Cancel or pause does nothing**: pause sends SIGSTOP; resume continues the job. Cancel wakes a paused job before stopping it.

## Sharing and security

This build is a web harness served on the same Mac that owns its files and MLX runtime. It is not a public multi-user deployment. Keep it bound to localhost; do not expose the server to the internet. A public hosted product needs user authentication, isolated workspaces, managed secrets, and a remote GPU worker.

## Foundation mark

`assets/foundation-mark.png` is cropped from the supplied Foundation logo image, preserving the provided symbol and transparent background.

## Benchmark evaluation

Forge's evaluation page supports individual runs and sequential suites. Suites reuse the selected runtime adapter, keep item-level predictions under each evaluation's `predictions/` directory, and report scores separately rather than combining unlike benchmark metrics.

Coverage includes general knowledge and science (MMLU, MMLU-Pro, GPQA, ARC, OpenBookQA), mathematical reasoning (GSM8K), commonsense and reading comprehension (HellaSwag, Winogrande, BoolQ, PIQA), structured reasoning (BBH logical deduction, temporal sequences, and word sorting), chart/image question answering (ChartQA), and code generation (HumanEval, MBPP, and the separate SWE-bench harness). Evaluation settings include an optional reasoning-mode toggle: MLX and Transformers apply model-template reasoning controls when declared, while OpenAI-compatible endpoints receive a High reasoning-effort request. Unsupported templates leave their defaults unchanged; Ollama has no universal reasoning-effort API field.

HumanEval runs generated Python only inside a Docker container with networking disabled, a read-only root filesystem, dropped Linux capabilities, and CPU, memory, and process limits. SWE-bench remains a separate agent-driven run. ChartQA needs a vision-capable model/runtime; model compatibility still determines whether a selected suite can cover both text and image tasks.


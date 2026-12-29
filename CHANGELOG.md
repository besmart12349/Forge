## v0.9.0: Official macOS app and Chat page refresh

- **Official macOS app.** Forge is distributed as a signed macOS app. The app bundle, `package.json`, the server API version, and the DMG name (`Forge-0.9.0.dmg`) are all 0.9.0. Signing and notarization still require the configured Apple Developer ID and notary credentials.
- **Chat page.** The former Run page is now Chat. The label changed in the sidebar, the workflow steps, the home actions, the command palette, and the Model Manager back link. The page keeps its internal route, so existing links and shortcuts still work.
- **Chat refresh.** Refreshed the Chat layout: a header with a Chat label, softer message bubbles, a rounded composer with a focus ring, a clearer welcome state, and a tidier settings panel.
- **Forge Ternary exports.** Exports stay valid after metadata finalization, and weights of any magnitude export without FP16 scale errors. Existing standalone Ternary exports that already had metadata applied need to be re-exported.
- **Release announcement.** The pop-up identifies v0.9.0 and lists the previous v0.8.5 notes.
- **Bug fixes and UI improvements.**

## v0.8.5: Official benchmark reports and interface polish

- **Official Forge benchmark reports.** Completed evaluations can be exported as branded PDF score reports with the Forge logo, version, anonymous installation tag, report/run IDs, UTC timestamps, benchmark metrics, coverage, confidence intervals where available, methodology notes, and a SHA-256 integrity stamp.
- **Report reliability fixes.** Added the missing ReportLab alignment constants and explicitly sourced confidence-interval values from the evaluation result, preventing PDF generation and lint failures.
- **Release announcement.** The Gemini-artwork popup now identifies v0.8.5 and lists official benchmark report exports.
- **Popup UI fixes.** Replaced the floating footer button with a proper flex layout, added a viewport-height limit and internal scrolling for small screens, improved keyboard dismissal/focus handling, and hid unavailable artwork instead of showing a broken-image icon.
- **Version consistency.** Updated the server API version, npm package, README, and macOS app bundle metadata to 0.8.5.
- **macOS signing fix.** Corrected the versioned app-bundle metadata and signed DMG output naming for v0.8.5. Signing and notarization still require the configured Apple Developer ID and notary credentials.
- **CI coverage.** Added popup/version consistency checks and installed the PDF reader used by report regression tests.

## v0.8.1: FMT and the Claude MCP server

- **FMT (Full Model Training).** New option in the training method picker. FMT takes a kernel model (a local folder or Hugging Face model ID), keeps its architecture and tokenizer, discards its weights, and initialises a literal model with random weights (normal, standard deviation 0.02, for every 2-D weight). That model is trained with continued pretraining (CPT) on raw text using full-weight updates.
- A finished FMT run publishes a standalone `model/` folder in the run directory: `config.json`, tokenizer files, `model.safetensors`, and `fmt_manifest.json`.
- FMT is local MLX only. It requires the CPT objective and full fine-tuning, accepts a learning rate of at most 0.01 (random weights need far more than the 0.00005 cap used for pretrained models), and cannot resume from a checkpoint or train vision models.
- **Claude MCP server.** `forge_mcp.py` lets Claude (desktop app or Claude Code) drive the local Forge app through its HTTP API. Every write needs `confirm=true`. See `docs/FORGE_MCP.md`.
- The server, `package.json`, and macOS packaging files were brought into version alignment.
- **Sidebar.** Every page has an icon; the numbered labels are gone.
- **Logo.** The Forge logo now shows in the sidebar, chat, and splash. It is served from `assets/forge-logo.png` (10 KB) instead of the unserved 918 KB root file.
- **Fixes.** The avatar endpoint returns 204 when no photo is set (no 404 on every load); Forge Advanced page headers lay out correctly; every script `index.html` loads is now served, which removes the 404s.
- **Startup.** The profile and setup menu no longer opens automatically; use the "Profile & setup" button. A small update announcement with the Forge logo appears once per version instead.

## Continuum runtime hardening (v0.8.1)

- **Memory writes require a request.** `remember_fact` is authorized only by an imperative save/remember request. Questions such as "Do you remember that film?" and mentions of the word no longer authorize a write.
- **Explicit work windows only.** Deadlines are inferred only from anchored phrases ("for 2 hours", "spend 3 days"). Descriptive quantities such as "a 90-minute lecture" no longer create deadline-governed tasks, and the OpenAI-compatible perseverance path never infers a deadline from conversation text.
- **Tool-mode contract honored.** A `native` provider profile no longer falls back to the prompted action envelope; only `auto` profiles may.
- **Running state is owned by a worker.** `POST /api/tasks/{id}/transition` no longer accepts `running`; use `/start` or `/run`, which acquire a lease.
- **No-progress guard fixed.** Runtime timestamps no longer make a repeated checkpoint look like progress, so a model that only repeats itself fails closed instead of spending its budget.
- **Failure classification.** Connection resets, truncated responses, and other transport errors become retryable provider errors instead of permanent task failures. Missing API-key configuration fails immediately rather than being retried. Upstream provider failures on `/v1/chat/completions` return 502, not 400.
- **Robustness.** Model-supplied counters cannot raise inside the executor; malformed timezone names are reported as settings errors instead of crashing every request; Dream reflects with the task's own model.
- **Spend ceiling and settings safety.** Each task is limited to 500 model calls. A damaged settings file returns 503, keeps `/health` readable, and leaves reminders pending.
- **Lifecycle and streaming.** Background workers survive a superseded lease, the scheduler survives database errors, and disconnected streams no longer leave a blocked thread.
- Added regression tests in `tests/test_continuum_hardening.py`.

## Expanded training-data ingestion (v0.8.1)

- Added ShareGPT and Alpaca/Dolly normalization plus common question/answer and input/output aliases across JSONL, JSON, CSV/TSV, Parquet, and Arrow/Feather.
- Added Arrow IPC and Feather readers, gzip-compressed JSONL/NDJSON/JSON/CSV/TSV/text, and JSON wrappers such as `train`, `data`, `examples`, `records`, and `rows`.
- Added raw-text document imports for Markdown, reStructuredText, HTML, XML, RTF, selectable-text PDF, DOCX, PPTX, ODT, and EPUB. Documents become CPT corpora, not fabricated SFT examples. PDF extraction uses pypdf; scanned PDFs require OCR beforehand.
- Preference records with `chosen`/`rejected` pairs receive an explicit unsupported-DPO error instead of being misread as SFT.
- Added regression tests for schema normalization, compressed files, document extraction, and slide ordering.

## Reasoning preservation and effort controls (v0.8.1)

- Added dataset recognition for inline think spans, assistant reasoning fields, and analysis/reasoning channels.
- Added reasoning-aware SFT validation and bounded Preserve/Low/Medium/High/Ultra training-data emphasis. Rebalancing is deterministic, train-split-only, capped per source example, and recorded in run metadata. Analysis-only examples are not oversampled; reasoning examples must also contain a final assistant answer.
- Structured reasoning in prompt/completion and Q+A rows is promoted into assistant messages in run-specific copies; the uploaded dataset remains unchanged. Remote Transformers training refuses to silently fall back when a model template cannot render structured reasoning.
- Added Auto/Low/Medium/High/Ultra inference effort. Model chat templates receive only declared `reasoning_effort` or `enable_thinking` controls; unsupported templates retain defaults. OpenAI-compatible endpoints receive the optional effort field; generic Ollama runs retain model defaults.
- Added regression tests for reasoning detection, train-only emphasis, structured-row normalization, and template-aware effort fallbacks.

## Experimental Forge Ternary export (v0.8.1)

- Added a Forge Ternary export option after local adapter fusion. It stores eligible matrix weights as four packed 2-bit ternary codes per byte plus FP16 per-group scales.
- Added group-size, threshold, and embedding/output-head plus vision/image preservation controls. Normalization weights, biases, and non-matrix tensors remain unmodified.
- Supports dense floating-point matrices and standard MLX-LM quantized matrices (dequantized one matrix at a time before ternarization); it processes weight shards sequentially.
- The artifact is a custom packed storage format, not a standard MLX-LM/Transformers checkpoint. A native MLX ternary layer and loader are not included yet; standard task benchmarks cannot run against the packed artifact in this release.
- Added focused tests for code packing, decoding, quantization shape, threshold validation, and protected tensor selection.
- Hardened export integrity: MLX packed weights are now matched with their scales and biases across all safetensors shards (previously a split weight was silently kept unquantized). Verification scans every ternary tensor for reserved code 3, non-zero padding codes, and non-finite or negative FP16 scales.

## Lower memory for local continued pretraining (v0.8.1)

- **Chunked CPT loss.** mlx-lm's default loss builds the full `[batch, seq, vocab]` logits tensor. For a 0.8B model with a large vocabulary that tensor, its softmax and its gradient dominate peak memory, and gradient checkpointing does not reduce it. Local CPT now runs through `cpt_train.py`, which uses `cpt_loss.py`: cross-entropy over token chunks, with each chunk recomputed in the backward pass. The maths is unchanged; the unit tests check loss and gradients against mlx-lm's default loss for tied and untied heads, and verify that unsupported LM-head layouts are rejected before training rather than falling back to the higher-memory default loss.
- **Measured on CPU MLX, not on a Mac yet.** With a 50k vocabulary and 1,024 tokens, peak memory fell from about 1.76 GiB to about 1.0 GiB in a synthetic test. Validate peak memory on Apple silicon before relying on it.
- **Scope.** Applies to local MLX CPT only; SFT, vision, and remote CUDA runs are unchanged. The Unsloth kernels that inspired this are Triton/CUDA and do not run on Metal, so this is a rewrite of the algorithm in MLX.

## Smaller training context windows (v0.8.1)

- **2K, 4K, 8K, and 16K options added, and the default lowered to 2K.** The first version of the context-window setting offered 32K as its smallest size; a Qwen3.5-0.8B run on a 24 GB Mac then failed twice with a Metal out-of-memory error, and the 32K floor was the prime suspect (it could not be ruled out from the run record available). The six larger options are unchanged. The memory note now recommends gradient checkpointing from 32K up.

## Full notification system (v0.8.1)

- **One lifecycle, end to end.** Starting training posts a persistent "Training started" notification that stays pinned in the panel (and as a system notification that waits for interaction) until the run finishes, fails, or is dismissed; the panel entry updates in place with step, progress, and a remaining-time estimate. A "Training halfway" notification fires once at 50% with the same estimate. Completion, failure, and cancellation replace the persistent entry with a final notification (training completions still include the exact parameter count).
- **Model downloads with real progress.** The Compute page can download a Hugging Face model (`POST /api/models/download`, `GET /api/downloads`): a progress entry updates in place as "Model downloading X%", then becomes "Model download complete" (or a failure notification with the error). Downloads that arrive outside Forge are still detected by the 15-second cache refresh, without double-notifying a download Forge itself started.
- **Remaining-time estimates.** `/api/jobs` and `/api/jobs/{id}` now include `elapsed_seconds` and `eta_seconds` for active jobs, computed server-side from the start time and current progress rate (no estimate when progress is 0 or the job looks stale). The Train monitors and the notification panel show the estimate as "about N min left".
- **Smarter system-alert triggering.** Browser alerts fire when the tab is hidden *or* the Forge window is not focused, are replaced in place by tag (one live notification per job/download, closed when it finishes), and progress alerts only re-fire at 25% milestones instead of on every update. Enabling browser alerts now shows a confirmation system notification so the permission result is visible immediately. Download progress state is in-memory only; a server restart clears in-flight entries and the cache listing remains the source of truth.

## Configurable training context window (v0.8.1)

- **The Train page now has a Context window setting** with 32K, 64K, 128K, 200K, 500K, and 1M tokens (later extended with 2K–16K options and a 2K default; see "Smaller training context windows" above), replacing the free-form max-sequence-length number field. The choice is sent as `max_seq_length` on every training run and applies to both SFT and CPT on local MLX, and to the remote CUDA worker, which receives the same `--max-seq-length` value.
- **Only the six offered values are accepted.** Requests carrying any other `max_seq_length` are rejected with a validation error. When no value is supplied (older API callers), the previous behaviour is unchanged: CPT defaults to 2048 and SFT passes no `--max-seq-length`.
- **Larger windows need much more memory.** The form notes that gradient checkpointing should be turned on for 128K and above, and that the base model's own context limit may be smaller than the largest options. CPT document chunking is unchanged.

## Exact parameter count after training (v0.8.1)

- **Completed runs now list the exact number of model parameters**, down to the single parameter with thousands separators (e.g. `1,544,320,000`), in the Run output, the training monitors, the Fine-tuned models list, and the completion notification. The run record stores `total_parameters` plus `base_parameters` and `adapter_parameters`, so the count survives a server restart.
- **Counting is exact, never estimated.** Base weights are counted from safetensors headers without loading or downloading weights. Quantized MLX models are unpacked to their logical shape from the config's quantization bits/group size (scales/biases are quantization metadata, not parameters); tied weights stored once are counted once; rotary buffers are excluded. LoRA/DoRA totals are base + adapter; full fine-tuning totals are the base count, since the adapter file holds the full weights.
- **Remote CUDA runs are covered too.** The remote worker counts the loaded model on the GPU host and writes `parameter_count.json` next to the adapter it returns, so the base count is reported without downloading base weights to the Mac.
- **Unknown stays unknown.** If a count cannot be determined exactly, Forge reports the reason instead of a rounded or guessed number, and the run still completes normally. Runs completed before this update have no count stored.

## Training workspace, live monitors, AutoTrain, dependencies, and benchmarks (2026-10-30)

### Training
- **One method menu** replaces the separate method and mode controls: LoRA (blue), QLoRA (green), Full fine-tune (yellow), Continued pretraining (red), and DoRA (purple). Each choice sets the same server fields as before.
- **Advanced settings** keeps every original control (layers, validation, checkpoints, reasoning, GPU target) in one collapsible panel. All controls keep their IDs, so existing behaviour is unchanged.
- **Live monitors** in a 2×2 grid: training and validation loss, memory (Forge process and host), throughput, and runtime with ETA, step count, peak memory, and progress. The server records loss and throughput points per step (capped at 2,000) and samples process memory.
- **Dependency prompts.** Starting a local training run without MLX, or an evaluation that needs Docker, shows what is missing. See Dependencies below.

### AutoTrain (Prepare page)
- Optional setting: train, watch the run, then score the new adapter on the benchmarks you pick, in order. Results and errors are stored with the run. A failed benchmark does not stop the others. If training fails, no benchmarks run.
- Benchmarks that need Docker (SWE-bench) ask for approval before training starts.

### Dependencies
- `deps.py` checks what each feature needs (MLX-LM, MLX-VLM, PyTorch and Transformers, mini-swe-agent and SWE-bench grading, Docker).
- Missing items are listed with the steps Forge can run. Python packages install into Forge's environment with pip. Docker Desktop installs with Homebrew (macOS) or winget (Windows, may need an admin prompt). On Linux, Forge only shows manual steps.
- Nothing installs until you approve. Forge never runs sudo or install scripts. Install output is shown, and the run starts once the dependency reports ready.
- The `/api/deps/*` endpoints back the notification (`deps_notice.js`).

### Benchmarks
- New: MMLU-Pro, ARC-Easy, Winogrande, and TruthfulQA (MC1). Each is listed in the Evaluate page and in AutoTrain. `GET /api/benchmarks` lists every benchmark and whether it needs Docker.
- Schemas were checked through the Hugging Face datasets-server summaries, not raw data. Check the first run of each new benchmark against its dataset page.
- MATH-500 is not included: its answers are LaTeX, which the numeric scorer cannot grade reliably.

### Fixes and tests
- Dependency gate runs after request validation, so bad requests still return 400.
- Test runs use a temporary data folder (`FORGE_DATA_DIR`). They no longer add datasets to your workspace.
- Progress text no longer shows a stray separator. Benchmark labels in AutoTrain align with their checkboxes.
- 223 offline tests (up from 148). CI lints `deps.py`.

### Not verified on hardware
- A real MLX training run with the live monitors, AutoTrain end to end, and the Docker Desktop install path on macOS. The monitors were checked in a headless browser with synthetic job data.
## Model cache fixes and cache controls (v0.8.1)

- **Cached models no longer drop randomly.** `cached_models()` hardcoded `~/.cache/huggingface/hub`, ignoring `HF_HUB_CACHE`/`HF_HOME`, so models downloaded to another cache never appeared. It now resolves the cache the same way huggingface_hub does.
- **Model ids no longer corrupt or vanish.** The old code replaced every `--` with `/`, turning `org/model--v2` into the undownloadable `org/model/v2`, and its `models--*--*` glob dropped single-segment ids like `gpt2`. Ids are now decoded by splitting on the first `--` only, and single-segment ids are kept.
- **Incomplete downloads no longer pose as ready models.** A hub directory with no snapshot files used to be listed as cached, then "dropped" when it failed to load or was cleaned up. Only directories with at least one snapshot file are offered in the model picker; incomplete ones are shown separately in the cache view.
- **Exported models are now listed.** Complete model folders in `forge-data/models` (MLX fusions) are included in the picker, not just Hugging Face cache entries.
- **Cache controls (Compute page + API).** `GET /api/cache` lists every cached model with source, path, size, completeness, and pin state. Pin a model to protect it, delete a single cached model (pinned models refuse deletion until unpinned), and `POST /api/cache/cleanup` removes only incomplete downloads — never a complete or pinned model. Pins live in `forge-data/cache-pins.json`.

## CPT now accepts Q+A datasets (v0.8.1)

- **CPT no longer requires text-only rows.** Chat (`messages`), prompt/completion, and Q+A (`user` + `assistant`) datasets are converted to plain text before training: chat rows become `User: …` / `Assistant: …` blocks in order, prompt/completion rows become prompt followed by completion, and Q+A rows become `User: …` / `Assistant: …`. Converted chunks carry only a `text` field, so mlx-lm still trains CPT with loss on the full sequence. Mixed-format datasets can train together as CPT; SFT still requires one format. Vision rows are still rejected for CPT, and CPT is still local MLX only.

## Repository review round 2 (2026-10-28)

### Benchmark scoring and evaluation
- **Scorer false positives fixed.** Prose such as "A cat sat on the mat" was graded as answer A, and an option mentioned mid-reasoning could beat the final answer. Answers are now read only from explicit markers or a final standalone line; anything else is recorded as unparsed rather than guessed.
- **ARC numeric labels.** Rows labelled 1–4 were graded against letters and never matched. They are now mapped to A–D.
- **Numeric answers.** GSM8K and other numeric tasks compare canonical values (`12.0` = `12`, `1,000` = `1000`, `$18` = `18`). `\boxed{}`, `####`, and "answer is" markers are recognized, and reasoning blocks are ignored.
- **Deterministic decoding.** Evaluation uses greedy decoding; the old "sampled" wording was wrong. Token budgets are per task type and can be overridden.
- **Statistics.** Each result reports a 95% Wilson interval, error, unparsed and truncated counts, latency, and library versions. MMLU results include a per-subject breakdown.
- **Run health.** A failing item is counted and the run continues. Five consecutive failures abort the run with the endpoint's message (for example, an invalid API key). A high unparsed rate produces a warning.
- **Per-item records.** Every run writes `predictions.jsonl`.
- **Paired comparison.** `GET /api/evaluations/compare?a=&b=` compares two runs on the same items with an exact McNemar test. It refuses different benchmarks and explains how to regenerate runs saved before predictions were recorded.

### Training and backend
- **CPT split leakage fixed.** The train/validation split now happens before long documents are chunked, so chunks from one document cannot land on both sides.
- **Vision image collisions fixed.** Two different images with the same file name, one in train and one in validation, no longer overwrite each other.
- **Failed data preparation cleans up.** A run folder created for run-specific data is removed if preparation fails.
- **Adapter export guards.** Adapters from the remote CUDA target (PEFT format) cannot be fused into MLX, and export refuses a base model that differs from the one the adapter was trained on.
- **Update restart target.** After an update, the server restarts `forge_app:app`, the app the launcher starts, not `server:app`.
- **Live progress for current mlx-lm.** mlx-lm 0.30 and later print a table instead of `Iter N: Train loss` lines. Forge parses that table as well as the legacy format.
- **Legacy tokens/sec.** In legacy mlx-lm output, `It/sec 0.512, Tokens/sec 456.789` reported 512 tokens/sec. The number parser no longer captures a fragment of the preceding value.
- **One log parser.** Local and remote jobs share one parser (`apply_log_line`), so the remote path no longer has its own regexes.
- **Remote CUDA worker.** Chat rows are not given a second beginning-of-sequence token. End-of-sequence tokens keep their loss, and only padding is masked. Adapter settings (rank, alpha, dropout) are configurable. The worker prints the `Iter n/N loss=` line Forge parses.
- **Streaming errors.** Connection and timeout errors during OpenAI-compatible and Ollama streaming are reported as engine errors. A chat stream stops its worker process when the client disconnects.
- **Adapter format checks.** An MLX adapter must contain `adapters.safetensors`; a Transformers adapter must contain `adapter_model.safetensors`.
- **Shared thinking split.** `split_thinking` lives in `engines.py` and is used by both chat and evaluation.
- **Temporary chat images** are removed after generation, including on errors.

### Setup and security
- **Profile is owner-only.** `forge-data/profile.json` is created with mode 0600 before it is written.
- **Avatar upload.** A non-numeric `Content-Length` returns 400 instead of an unhandled error.

### Tests and CI
- 148 offline tests (up from 72), covering the scorer, statistics, log parsing, training data planning, export guards, the compare endpoint, the remote worker's helpers, and the fixes above.
- CI installs `httpx` (needed by `TestClient`), runs pyflakes on all Python modules and the tests, and compiles the new modules.

### Not verified on hardware
- MLX training and chat, the mlx-lm table parser against a live run, mlx-vlm, the Transformers engine, the remote CUDA worker, and SWE-bench. These are covered by unit tests and mock servers only.
- The interface does not yet display the new fields (confidence intervals, errors, unparsed counts, per-subject results, validation loss, live accuracy, or the comparison control). The API returns them.

## Multi-engine release

- Added **Transformers** (PyTorch on CUDA, Apple MPS, or CPU) and **Ollama** as inference and evaluation engines, alongside MLX and OpenAI-compatible endpoints.
- New `engines.py` holds all engine calls. Chat and the benchmark evaluator use the same code, so cloud behaviour is identical in both places.
- Remote calls retry 429 and 5xx responses with backoff and report HTTP status, endpoint, and a hint for 401/403.
- New `/api/engines` (engine availability) and `/api/cloud/test` (connection check: lists models, confirms the model, sends a test reply). The API key is never echoed back.
- `mlx_chat.py` is now `local_chat.py`, which runs MLX or Transformers in a separate process so a crash cannot take the server down.
- UI: runtime menus list all four engines, Connection settings has a server-type choice and a **Test connection** button, and labels no longer assume MLX.
- Fixed Ollama model matching (Ollama reports `name:latest`).
- Not verified on real hardware: MLX inference, the Transformers engine (needs PyTorch and a model download), remote CUDA training, and Ollama with a real model. Cloud and Ollama API paths were tested against mock servers.

# Changelog

## Bug fixes (repository review, 2026-10-26)

Found by reading every file, compiling and linting all Python, validating the JavaScript and data, and exercising the running server.

### Critical
1. **Server would not start.** `server.py` mounted `/assets`, but the repository had no `assets/` folder (the logo sat at the root). Uvicorn crashed at import. Fixed: the logo is now at `assets/foundation-mark.png`, and the mount is guarded so a missing folder cannot crash startup.
2. **Launcher lacked the executable bit.** `run_forge.command` was committed as `100644`, so double-clicking did nothing on a fresh clone. Fixed: committed as executable.
3. **Canceling a paused job hung.** A SIGSTOP-ed process ignores SIGTERM until it is resumed (reproduced with a real process on POSIX; macOS uses the same signal semantics). Fixed: cancel sends SIGCONT before SIGTERM, locally and over SSH.

### High
4. **Failed training launches stayed "queued" on disk.** If the process could not start, only evaluation records were marked failed, so the run file kept `queued` and the UI would treat it as live after a restart. Fixed: training records are marked failed too.
5. **Remote training showed no progress or loss.** The Trainer's dict logs (`{'loss': ...}`) do not match the server's regex. Fixed: a logging callback prints `Iter n/N loss=x`.
6. **Remote LoRA gradients could be missing.** Gradient checkpointing with frozen embeddings leaves LoRA layers without gradients. Fixed: `enable_input_require_grads()` and non-reentrant checkpointing.
7. **SSH option injection.** A host beginning with `-` (for example `-oProxyCommand`) was accepted and passed to `ssh`/`scp` as an option. Fixed: the host must start with a letter, digit, `_`, or `@`. Verified: returns 400.
8. **Job ordering was wrong across days.** Timestamps were `HH:MM:SS` with no date, so the job list sorted by time of day. Fixed: timestamps include the date.

### Medium
9. **Stray personal data in the repository.** `evaluation.json` contained a local Mac path with a username and a failed run; `dataset.json` was a run record. Both removed. The sample dataset moved to `examples/sample_train.jsonl`.
10. **Bytecode and runtime data committed.** `.pyc` files were tracked. Removed, and a `.gitignore` now excludes them, `forge-data/` and `.venv/`.
11. **Metrics history raced with other threads.** Now updated under the lock.
12. **Unknown field sent to OpenAI-compatible servers.** `repetition_penalty` is now sent only when it differs from 1.0, so strict OpenAI servers accept the request.
13. **Launcher opened the browser before the server was ready.** It now waits for the server, checks for `lzma`, checks Python 3.11+, and reports clear errors.
14. **Unused code in the benchmark scorer.** Removed a redundant import inside the loop and an unused variable.
15. **Corrupt reads.** `get_job` read a file without an explicit encoding; fixed.

### Known limitations (not changed)
- Local chat reloads the MLX model on every message, which is slow. A persistent worker would fix it.
- The metrics endpoint runs a remote `nvidia-smi` on each poll, up to 4 seconds per call.
- The launcher's zsh-specific syntax was checked with bash only. Test it once on a Mac.
- Remote training pads with the EOS token and then masks padding, so real EOS tokens are masked too.

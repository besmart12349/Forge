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

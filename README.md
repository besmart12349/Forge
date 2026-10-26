# Forge by Foundation

Forge is a local-first web harness for the Prepare → Train → Run → Evaluate → Export workflow. It fine-tunes models with MLX-LM on Apple silicon, runs full-screen local or remote chat, evaluates public benchmarks, and exports adapters.

## Start Forge

On an Apple silicon Mac with Python 3.11 or later, double-click `run_forge.command`. The first start creates a local Python environment and installs the app dependencies. Forge opens at `http://127.0.0.1:8765`.

You can also start it from Terminal:

```sh
cd /path/to/outputs
chmod +x run_forge.command
./run_forge.command
```

Forge binds to localhost. The browser UI talks to the local Python API; datasets, adapters, exports, and job logs are stored under `forge-data/` beside the app.

## What works

- Upload and validate JSONL, JSON, CSV, and TXT datasets. Supported MLX-LM rows include chat `messages`, `prompt` + `completion`, and `text`.
- Start real LoRA, DoRA, or full fine-tuning through `mlx_lm.lora`; resume training from a saved adapter checkpoint.
- Start real LoRA fine-tuning on an NVIDIA cloud machine over SSH/SCP. The remote worker uses PyTorch, Transformers, Datasets, and PEFT, streams its logs back, and copies the finished adapter into the local Forge workspace.
- Stream subprocess logs, reported iteration/loss/token speed, and real host CPU, host memory, and Forge process readings into the live system monitor. NVIDIA GPU utilization and VRAM are queried from the remote worker; MLX GPU utilization is reported as unavailable rather than estimated.
- Pause, resume, and stop active local runs; remote NVIDIA jobs receive matching process signals over SSH.
- Run real local inference through MLX-LM with an optional Forge adapter.
- Control maximum output tokens, temperature, top-p, repetition penalty, system prompt, model, runtime, and fine-tuned adapter in the full-screen Run chat.
- Evaluate models on public ARC-Challenge, HellaSwag, GSM8K, MMLU, and GPQA Diamond splits. Evaluation can use local MLX or an OpenAI-compatible cloud inference endpoint and reports deterministic sampled accuracy. Results and progress are stored under `forge-data/evaluations/`.
- Run SWE-bench Lite or SWE-bench Verified with Mini-SWE-agent generating repository patches and the official SWE-bench Docker grader scoring them. SWE-bench requires Docker Desktop, the optional agent/grader packages installed by the launcher, and at least 120 GB of free disk space for Docker images; Apple Silicon container images may run slowly.
- Connect inference to an OpenAI-compatible `/v1/chat/completions` endpoint, including vLLM and llama.cpp servers. The URL, model, and key are kept in the browser session; the key is passed to the local Forge server for the request and is not written into Forge data files.
- Fuse adapters into MLX model folders, export GGUF where the base model type is supported by MLX-LM, or push to a Hugging Face repository.

The first MLX use may download model weights. Hugging Face upload requires a write token. GGUF export is limited by MLX-LM support for the base model architecture. Native Metal GPU utilization is not exposed by MLX to this app, so Forge shows measured host/process CPU and memory and clearly labels GPU utilization as unavailable.

For SSH cloud training, choose **Remote GPU · SSH / CUDA** under Train → Compute target. Set up SSH key access from this Mac, enter the host and working directory, then use **Prepare GPU worker**. Forge creates a virtual environment that reuses the remote host's CUDA PyTorch and installs Transformers, Datasets, PEFT, and Accelerate. Then start training; Forge transfers the validated dataset and worker, streams logs, and copies the adapter back.

## Sharing and security

This build is a web harness served on the same Mac that owns its files and MLX runtime. It is not a public multi-user deployment. Keep it bound to localhost; do not expose the server to the internet. A public hosted product needs user authentication, isolated workspaces, managed secrets, and a remote GPU worker.

## Foundation mark

`assets/foundation-mark.png` is cropped from the supplied Foundation logo image, preserving the provided symbol and transparent background.

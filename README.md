# Forge

<p align="center">
  <img src="C13CE61B-75EE-4901-84CF-B10FED205645.PNG" alt="Forge logo" width="220" />
</p>

<p align="center">
  <strong>A local-first workspace for building, fine-tuning, evaluating, and exporting AI models.</strong>
  <br />
  Prepare your data. Train on your hardware. Run models locally or remotely. Measure what changed.
</p>

<p align="center">
  <a href="https://github.com/besmart12349/Forge/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/besmart12349/Forge?style=for-the-badge&color=20252b" /></a>
  <a href="https://github.com/besmart12349/Forge/network/members"><img alt="GitHub forks" src="https://img.shields.io/github/forks/besmart12349/Forge?style=for-the-badge&color=20252b" /></a>
  <a href="https://github.com/besmart12349/Forge/issues"><img alt="GitHub issues" src="https://img.shields.io/github/issues/besmart12349/Forge?style=for-the-badge&color=20252b" /></a>
  <img alt="Platform" src="https://img.shields.io/badge/Apple%20silicon-MLX-555?style=for-the-badge" />
  <img alt="Status" src="https://img.shields.io/badge/Project-active%20development-397a59?style=for-the-badge" />
</p>

<p align="center">
  <a href="#-get-started">Get started</a> ·
  <a href="#-what-you-can-do">Features</a> ·
  <a href="#-how-forge-fits-together">How it works</a> ·
  <a href="#-documentation">Documentation</a> ·
  <a href="#-contributing">Contributing</a>
</p>

---

## Build with your models, not around them.

Forge brings the core model-development workflow into one workspace. Prepare datasets, fine-tune models, run inference, evaluate results, and export checkpoints without stitching together a pile of disconnected tools.

Designed around local-first workflows and Apple silicon, Forge also connects to remote NVIDIA machines and OpenAI-compatible model servers when you need more compute or a different runtime.

**One workspace. The full model workflow. Your choice of compute.**

## ✨ What you can do

| Workspace | What it is for |
| --- | --- |
| **Overview** | Get a high-level view of your workspace, recent activity, and model work. |
| **Registry** | Organize base models, adapters, and exports with metadata, notes, tags, and model cards. |
| **Dataset Lab** | Inspect dataset quality, compare overlap, deduplicate samples, and build weighted dataset mixes. |
| **Experiments** | Track runs, annotate results, compare scores, and keep an experiment history. |
| **Playground** | Run models, compare outputs, and explore inference behavior. |
| **System** | Inspect the local environment, storage, and runtime diagnostics. |

### Model development

- **Fine-tuning:** Run LoRA, DoRA, or full fine-tuning with MLX-LM on Apple silicon.
- **Continued pretraining:** Adapt a base model to domain-specific raw text with local MLX.
- **Reasoning-aware training:** Preserve supported reasoning traces and structured reasoning fields in training data.
- **Vision workflows:** Work with image-bearing datasets and compatible vision-language model runtimes.
- **Remote training:** Launch LoRA jobs on NVIDIA CUDA machines over SSH; monitor logs and retrieve completed adapters.
- **Checkpoint management:** Resume supported adapter runs and keep model artifacts organized.

### Inference and evaluation

- **Multiple runtimes:** Use MLX, Transformers, Ollama, or an OpenAI-compatible endpoint.
- **Streaming chat:** Inspect model responses as they are generated, with optional display of supported reasoning output.
- **Model comparison:** Run side-by-side inference and inspect latency and approximate throughput.
- **Benchmarking:** Evaluate general knowledge, reasoning, math, vision, and coding tasks.
- **Experiment analysis:** Review per-item predictions, compare benchmark runs, and inspect statistical results where supported.

### Export and compression

- Fuse supported adapters into standard MLX model folders.
- Export supported architectures to GGUF.
- Push compatible model outputs to Hugging Face.
- Convert pretrained Hugging Face checkpoints without running a training job.
- Experiment with **Forge Ternary**, a custom post-training compression format.

> Forge is designed to make model workflows easier to inspect and manage—not to hide compatibility constraints. Supported runtimes, architectures, and export formats are identified throughout this README.

## 🚀 Get started

### Requirements

- macOS on Apple silicon for local MLX training and inference.
- Node.js 18 or later.
- Python 3.11 or later, built with `lzma` support, for the full application.
- Internet access for installing dependencies and downloading models. Once model files and dependencies are available locally, supported workflows can run on-device.

### Run the full application

Clone the repository and start Forge:

```bash
git clone https://github.com/besmart12349/Forge.git
cd Forge

npm install
npm run setup:python
npm run forge
```

Then open **http://127.0.0.1:8765**.

The Python setup creates a project-local `.venv` and installs Forge's Python dependencies without modifying a system-managed Python environment. Both setup and launch check for a compatible Python interpreter. Set `PYTHON` to the path of a specific base interpreter before setup if necessary.

### macOS launcher

On an Apple silicon Mac with Python 3.11 or later, you can also launch Forge using:

```bash
chmod +x run_forge.command
./run_forge.command
```

The launcher creates the local Python environment and installs the required dependencies on first use, then opens Forge at **http://127.0.0.1:8765**.

### Run the interface preview

To preview the frontend without the Python backend:

```bash
npm install
npm start
```

Open **http://127.0.0.1:4173**.

This is a static UI preview only. Training, chat, dataset operations, evaluation, exports, and backend updates require the full application. Opening `index.html` directly is also limited to viewing the interface.

## 🧠 How Forge fits together

Forge follows a practical model workflow:

```text
       PREPARE
          │
          ▼
        TRAIN ───────► RUN
          │             │
          ▼             ▼
      EXPERIMENTS ◄── EVALUATE
          │
          ▼
        EXPORT
```

1. **Prepare** — Import and inspect datasets, validate schemas, profile data quality, and create reusable dataset mixes.
2. **Train** — Fine-tune a supported base model locally or send a supported LoRA job to a remote NVIDIA machine.
3. **Run** — Chat with models through a supported local or connected inference engine.
4. **Evaluate** — Run benchmarks, inspect individual predictions, and compare experiment results.
5. **Export** — Fuse adapters, convert compatible checkpoints, or create experimental compressed artifacts.

Training is optional. You can import a pretrained model and use Forge's conversion and export workflows without fine-tuning it first.

## ⚙️ Compute and runtime support

Forge separates the workspace from the compute engine, so you can use different backends for different tasks.

| Runtime | Where it runs | Typical use |
| --- | --- | --- |
| **MLX** | Apple silicon Mac | Local inference, MLX adapters, and local fine-tuning |
| **Transformers** | CUDA, Apple MPS, or CPU | Inference with compatible PyTorch models and PEFT adapters |
| **Ollama** | Local or LAN server | Local model serving and chat |
| **OpenAI-compatible** | Configured API endpoint | OpenAI, vLLM, llama.cpp, LM Studio, and compatible services |

The available training methods depend on the selected runtime and model architecture. Forge supports local MLX-LM LoRA, DoRA, and full fine-tuning, plus supported MLX-VLM workflows. Remote SSH training currently targets LoRA on NVIDIA CUDA.

For remote training, configure SSH key access, select **Remote GPU · SSH / CUDA**, enter the host and working directory, and use **Prepare GPU worker**. Forge transfers the validated dataset and worker, streams job logs, and retrieves the completed adapter.

## 📊 Dataset and experiment tools

Forge accepts structured training data in formats including JSONL/NDJSON/JSON, CSV/TSV, Parquet, Arrow IPC, and Feather. It recognizes common instruction-tuning formats such as chat messages, ShareGPT conversations, Alpaca-style instruction/input/output, prompt/completion, and question/answer.

Dataset Lab can help you:

- Inspect schema coverage and dataset hygiene.
- Identify sampled duplicates and compare overlap between datasets.
- Create deduplicated copies without rewriting source uploads.
- Build weighted text mixes for training.

Experiment history stores run annotations and scores. Forge also supports user-defined exact-match benchmarks and paired comparisons for supported benchmark runs.

## 🧪 Evaluation

Forge includes evaluation workflows for a range of task types:

- **Knowledge and science:** MMLU, MMLU-Pro, GPQA Diamond, ARC, and related tasks.
- **Reasoning and mathematics:** GSM8K and selected BBH tasks.
- **Language understanding:** HellaSwag, Winogrande, BoolQ, TruthfulQA, and others.
- **Vision:** ChartQA with a compatible vision-capable model and runtime.
- **Code:** HumanEval, MBPP, BigCodeBench, and a supported LiveCodeBench subset.

Evaluation results include item-level predictions and task-specific metrics. Supported general benchmark runs report accuracy with a 95% Wilson interval; paired comparisons can use an exact McNemar test.

**Important:** A benchmark name in the interface does not mean every model/runtime combination can run it. Vision tasks require vision support. LiveCodeBench is explicitly reported as a Forge subset score, not the full official score. SWE-bench requires repository-specific grading environments and is not represented by a lightweight substitute.

Code evaluation executes generated code. Forge's local code runners are not a hardened security boundary for hostile submissions; use an appropriately isolated environment when evaluating untrusted code.

## 📦 Export and Forge Ternary

Forge can export supported models and adapters to formats used by compatible inference tools:

- **MLX:** Fuse supported adapters into MLX model folders.
- **GGUF:** Export architectures supported by the installed MLX-LM conversion path.
- **Hugging Face:** Export or upload compatible model artifacts. Uploading requires a Hugging Face write token.
- **Base-model conversion:** Convert a pretrained Hugging Face model without training, with optional 4-bit quantization for supported MLX and Hugging Face outputs.
- **Forge Ternary:** Create an experimental compact artifact from a supported base checkpoint or locally fused model.

### Forge Ternary — experimental

Forge Ternary is a custom post-training quantization format. Its current exporter packs eligible matrix weights into 2-bit ternary codes with FP16 group scales, while preserving selected tensors such as embeddings and output heads by default. The export includes a manifest with tensor metadata and reconstruction-quality measurements.

**Compatibility matters:** Forge Ternary is not a standard MLX-LM or Transformers checkpoint. Direct ternary inference is not currently available in the standard runtimes. Its per-group calibration minimizes local weight reconstruction error; it does not guarantee better end-to-end model quality. Keep the original checkpoint and benchmark the exported artifact before relying on it.

## 🔒 Local-first by design

Forge binds its full application server to **localhost** by default. Workspace datasets, adapters, exports, and job records are stored locally under `forge-data/` beside the app.

A few important security details:

- Do not expose this development build directly to the public internet.
- A local profile is configuration metadata, not an authentication system.
- API keys and access tokens should be configured for the relevant runtime; profile metadata does not persist them.
- Remote training uses SSH key-based access.
- Treat generated code and untrusted datasets with appropriate care.

Forge is a local workspace, not a hardened multi-user hosting platform. A public deployment would require authentication, isolated workspaces, managed secrets, and appropriately isolated compute workers.

## 🗂️ Project structure

```text
Forge/
├── server.py             FastAPI backend and model workflow APIs
├── engines.py            MLX, Transformers, Ollama, and API engines
├── benchmark_eval.py     Benchmark execution
├── bench_scoring.py      Scoring and statistical utilities
├── remote_train.py       Remote CUDA training worker
├── index.html            Forge interface
├── package.json          Node scripts
├── requirements.txt      Python dependencies
├── assets/               Foundation visual assets
├── examples/             Example training data
├── tests/                Automated tests
└── forge-data/           Local runtime data (created on launch)
```

Additional modules support dataset handling, training, model conversion, workspace tools, and the local application launcher.


## Neural Playground

Neural Playground inspects local full-model checkpoints by reading their model config and Safetensors tensor headers. It maps supported text-transformer blocks, tensor shapes, dtypes, parameter counts, and recognizable attention / feed-forward / normalization roles. It does not load a complete model to render the graph.

The initial editor supports **transformer-block pruning and reindexing** for supported text-only checkpoints. Saving creates a separate checkpoint: retained tensor values are copied byte-for-byte, layer keys are reindexed, and the model configuration is updated to match the new depth. The original model is unchanged. Multimodal architectures and unfused adapters are rejected rather than exported incorrectly.

**Auto analyze** inspects the selected local checkpoint. **Auto optimize** compares sampled adjacent-block weight projections and proposes high-similarity candidates. This is a structural heuristic, not proof of behavioral redundancy or a substitute for validation. Review suggestions, then test the saved model with perplexity, task benchmarks, and real prompts before relying on it.

## Benchmark comparison and code execution

Forge can compare two completed individual evaluations or suites using their saved item-level predictions. Suite comparisons are reported separately for each benchmark, and code tasks are paired by task identifier where available.

HumanEval, MBPP, BigCodeBench, and LiveCodeBench execute generated Python in local resource-limited subprocesses. This is **not a secure sandbox** and does not guarantee hostile-code isolation or network isolation. Use only trusted models and outputs. SWE-bench remains a separate container-backed workflow.

## 🛠️ Development

Run the automated Python test suite:

```bash
python3 -m unittest discover -s tests -v
```

Run the JavaScript checks:

```bash
npm run check
```

## 🤝 Contributing

Forge is evolving. Bug reports, reproducible issues, thoughtful feature proposals, and pull requests help improve the project.

- **Found a bug?** [Open an issue](https://github.com/besmart12349/Forge/issues/new).
- **Have an idea?** Start a discussion in an issue before building a large change.
- **Want to contribute?** Fork the repository, make a focused change, run the relevant checks, and open a pull request with a clear explanation.

When reporting a problem, include your macOS version, hardware, Python version, selected runtime, model architecture, and the relevant error or log output. Never include API keys, access tokens, or other secrets.

## ⭐ Support Forge

If Forge is useful to you, consider giving the repository a star. It helps other developers discover the project and gives the work behind it visibility.

**[Star Forge on GitHub](https://github.com/besmart12349/Forge/stargazers)** · **[Explore the source](https://github.com/besmart12349/Forge)** · **[Report an issue](https://github.com/besmart12349/Forge/issues)**

---

<p align="center">
  <sub>Forge by Foundation · Build, run, and understand your models.</sub>
</p>

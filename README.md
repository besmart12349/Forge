# Forge-persistent

<p align="center">
  <img src="C13CE61B-75EE-4901-84CF-B10FED205645.PNG" alt="Forge logo" width="220" />
</p>

<p align="center">
  <strong>Persistent's internal model-training and development engine.</strong>
  <br />
  Build our models. Train our checkpoints. Evaluate what changed.
</p>

<p align="center">
  <a href="https://github.com/besmart12349/Forge-persistent/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/besmart12349/Forge-persistent?style=for-the-badge&color=20252b" /></a>
  <a href="https://github.com/besmart12349/Forge-persistent/network/members"><img alt="GitHub forks" src="https://img.shields.io/github/forks/besmart12349/Forge-persistent?style=for-the-badge&color=20252b" /></a>
  <a href="https://github.com/besmart12349/Forge-persistent/issues"><img alt="GitHub issues" src="https://img.shields.io/github/issues/besmart12349/Forge-persistent?style=for-the-badge&color=20252b" /></a>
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

## Forge is the engine behind Recursive development.

Forge is Persistent's internal tool for preparing datasets, fine-tuning models, running evaluations, exporting checkpoints, and building the Recursive model family. It is an engineering tool for Persistent's own development work.

Designed around local-first workflows and Apple silicon, Forge also connects to remote compute and compatible model servers.

**Persistent builds Recursive. Forge trains it. Continuum powers it.**



## Persistent architecture

- **Persistent** is the company.
- **Forge** is Persistent's internal training and model-development engine.
- **Recursive** is Persistent's model family.
- **Continuum** is the always-on agent and continuity architecture powering Recursive.

Continuum is model-independent. It can connect to models served through Ollama or
an OpenAI-compatible API, while keeping its provider selection, clock, durable memory,
registered tools, and always-on workflows consistent.

See the [Recursive + Continuum model-independent runtime guide](docs/RECURSIVE_CONTINUUM_MODEL_AGNOSTIC_RUNTIME.md).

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
- **MIC (Mass Information Cluster Training):** Create a new model from random weights using a Zeither Kernel architecture/tokenizer blueprint, stream a large uploaded corpus into topical clusters, interleave the clusters, and train all weights from scratch with CPT on Apple MLX. Kernel weights are never loaded. See [MIC documentation](docs/MIC.md).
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

### OpenAI GDPval

Forge can discover and run the public GDPval work-task subset from `openai/gdpval`. It preserves task IDs, prompts, rubrics, sector/occupation metadata, and reference-file relationships, and saves generated deliverables in each evaluation folder.

- The public gold subset contains **220 tasks across 44 occupations and 9 sectors**.
- The full research set contains **1,320 tasks**. Forge never presents the public subset as the full benchmark.
- The downloaded Hugging Face snapshot is pinned to a resolved commit SHA and cached under Forge's data directory.
- The default safety filter excludes sexual and intoxicant-related tasks. A safety-filtered run reports exact included/excluded counts and is not directly comparable with public gold or full-research scores.
- GDPval is work-product-oriented. Forge does not invent an official automated score or API: results are exported for expert/human review and explicitly marked `human_review_required`.
- Missing assets and model or runtime failures remain visible in JSON/CSV exports instead of being silently omitted.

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
git clone https://github.com/besmart12349/Forge-persistent.git
cd Forge-persistent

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

## Continuum integration export

The Export workspace includes an optional **Enable Continuum integration** setting.
Forge packages a versioned Continuum control protocol, model contract, opt-in
runtime bridge, and verification manifest alongside standard model exports.
MLX/Hugging Face exports include a `continuum/` directory; GGUF receives a
separate `.gguf.continuum/` sidecar.

This is deliberately non-invasive: standard inference engines can load the model
normally and ignore the Continuum files. The bundle does not modify weights,
tokenizer assets, chat templates, or inference configuration, and it does not
auto-run code. Forge labels this **Continuum-compatible**. It does not claim
Continuum-native training unless a separate training and evaluation process
has verified that behavior. Forge-only Ternary exports are not eligible; use
Ternary + MLX for a standard model plus Continuum bundle.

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

- **Found a bug?** [Open an issue](https://github.com/besmart12349/Forge-persistent/issues/new).
- **Have an idea?** Start a discussion in an issue before building a large change.
- **Want to contribute?** Fork the repository, make a focused change, run the relevant checks, and open a pull request with a clear explanation.

When reporting a problem, include your macOS version, hardware, Python version, selected runtime, model architecture, and the relevant error or log output. Never include API keys, access tokens, or other secrets.

## ⭐ Support Forge

If Forge is useful to you, consider giving the repository a star. It helps other developers discover the project and gives the work behind it visibility.

**[Star Forge on GitHub](https://github.com/besmart12349/Forge-persistent/stargazers)** · **[Explore the source](https://github.com/besmart12349/Forge-persistent)** · **[Report an issue](https://github.com/besmart12349/Forge-persistent/issues)**

---

<p align="center">
  <sub>Forge · Persistent's internal model-training and development engine.</sub>
</p>

## Continuum runtime for Recursive

The Continuum runtime in this repository is model-independent. It connects to local
Ollama models or any compatible OpenAI-style chat endpoint, with shared provider
selection, clock context, durable memory, registered actions, and an always-on
reminder scheduler.

Start the runtime after installing Forge's Python environment:

~~~~bash
npm run persistent:serve
~~~~

Install the default Gemma 4 E2B example model in Ollama:

~~~~bash
npm run persistent:install-model
~~~~

For provider configuration, model discovery, tool-call modes, and the model-agnostic
architecture, see the [Recursive + Continuum runtime guide](docs/RECURSIVE_CONTINUUM_MODEL_AGNOSTIC_RUNTIME.md).


## Continuum activation contract

Continuum ships as an opt-in sidecar with supported standard model exports. It
does not activate merely because the model is downloaded. Ordinary inference
works without Continuum-aware software. An application that implements the
Continuum host contract can opt in per request using a top-level
`perseverance` object with mode `balanced` or `unlimited`; omitting that
field requests ordinary inference. The host consumes this field and forwards
only the normal messages payload to the underlying model API.

Each bundle includes a versioned protocol, request JSON Schema, parser bridge,
model contract, and SHA-256 integrity manifest. The bridge parses control
requests only; the host remains responsible for validating and executing them.
This is Continuum-compatible packaging, not proof that Continuum behavior was
trained into the model weights.

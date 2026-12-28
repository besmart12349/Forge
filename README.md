# Forge

<p align="center">
  <a href="https://github.com/besmart12349/Forge/raw/refs/heads/main/Forge-0.8.5.dmg">
    <img src="https://img.shields.io/badge/Download-Forge%20for%20macOS-111111?style=for-the-badge&logo=apple&logoColor=white" alt="Download Forge for macOS" />
  </a><br />
  <sub>macOS 13+ · Apple silicon and Intel · Python 3.11+ and internet required on first launch. This build is not signed or notarized, so macOS may warn before opening.</sub>
</p>

**Current version: v0.8.5**

## Current version update

- Official benchmark reports.
- Bug fixes and minor improvements.
- macOS signing fix.
- Redesigned Train page
- New system monitor in train
- Redesigned export page 

## Last major update · v0.8.1

- Claude desktop MCP server: Claude can drive the local Forge app.
- FMT (Full Model Training): build a literal model from a kernel and train it from scratch.
- Ternary 2.0: ternary model exports.
- Bug fixes and stability improvements.

<p align="center">
  <img src="assets/Gemini_Generated_Image.jpeg" alt="Forge — model development and training" width="100%" />
</p>

<p align="center">
  <strong>Persistent's model-training and development engine.</strong><br />
  Prepare data. Train models. Evaluate results. Export checkpoints.
</p>

## Description

Forge is a local-first workspace for developing and evaluating machine-learning models. It brings dataset preparation, training, inference, benchmarking, experiment tracking, and model export into one application.

Built with Apple silicon and MLX workflows in mind, Forge also supports compatible Transformers, Ollama, OpenAI-style API, and remote NVIDIA CUDA workflows.

## Start

**Requirements**
- macOS on Apple silicon for local MLX workflows.
- Node.js 18+
- Python 3.11+ with `lzma` support.

**Install and launch**

```bash
git clone https://github.com/besmart12349/Forge.git
cd Forge
npm install
npm run setup:python
npm run forge
```

Open **http://127.0.0.1:8765**.

On macOS, you can alternatively run `./run_forge.command` after making it executable:

```bash
chmod +x run_forge.command
./run_forge.command
```

## Updating

Pull the latest changes from the main branch, then refresh dependencies and restart Forge:

```bash
git pull origin main
npm install
npm run setup:python
npm run forge
```

If Forge is already running, stop it before restarting.

## Specs and info

| Area | Capabilities |
| --- | --- |
| **Data** | JSONL, JSON, CSV, TSV, Parquet, Arrow IPC, and Feather |
| **Training** | MLX-LM LoRA, DoRA, full fine-tuning, supported vision workflows, and remote CUDA LoRA |
| **MIC** | Mass Information Cluster Training for training a model from randomly initialized weights using clustered corpus data |
| **Inference** | MLX, Transformers, Ollama, and OpenAI-compatible endpoints |
| **Evaluation** | Knowledge, reasoning, math, vision, and code benchmarks; Forge-issued PDF score reports with SHA-256 integrity stamps |
| **Export** | MLX, GGUF, Hugging Face, and experimental Forge Ternary |
| **Continuum** | Optional Continuum-compatible sidecar packaging for supported standard model exports |

**Runtime details**
- Local application server: `127.0.0.1:8765`
- Frontend-only preview: `npm start` at `127.0.0.1:4173` (UI preview only; backend features are unavailable).
- Local workspace data is stored in `forge-data/`.
- Training and export support varies by model architecture and runtime. Experimental Forge Ternary files are not standard MLX-LM or Transformers checkpoints.

**Useful commands**

```bash
python3 -m unittest discover -s tests -v
npm run check
```

Forge is under active development. Report bugs and feature requests through [GitHub Issues](https://github.com/besmart12349/Forge/issues).

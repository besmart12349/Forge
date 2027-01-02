<p align="center">
  <img src="assets/3289942A-0FDE-4096-8C31-427DA6838DED.JPEG" alt="Forge — model development and training" width="100%" />
</p>

# Forge

**Current version: v0.9.0**

## What's new in v0.9.0

- Official macOS app: Forge is distributed as a signed macOS app.
- Chat page: the former Run page is now Chat, with a refreshed layout, message bubbles, and composer.
- Forge Ternary exports work for any weight magnitude and keep their metadata after export.
- Bug fixes and UI improvements.

## Forge

Forge is a local-first workspace for building, training, running, evaluating, and exporting machine-learning models. It brings model development workflows into one desktop application, with Apple silicon and MLX support at its core.

## Download the official macOS app

<p align="center">
  <a href="https://github.com/brennaniwells/Persistent-Forge/raw/refs/heads/main/Forge-0.9.0.dmg">
    <img src="https://img.shields.io/badge/Download-Forge%20for%20macOS-111111?style=for-the-badge&logo=apple&logoColor=white" alt="Download Forge for macOS" />
  </a><br />
  <sub>macOS 13+ · Apple silicon and Intel · Python 3.11+ and internet required on first launch.</sub>
</p>

### If macOS blocks Forge from opening

If macOS displays a security warning when you first open Forge, and you downloaded it from the official Forge repository:

1. Open **Finder** and locate Forge in your **Applications** folder.
2. **Control-click** (or right-click) the Forge app.
3. Select **Open** from the menu.
4. When the confirmation dialog appears, select **Open** again.

This approval is generally only required the first time you launch the app. Only bypass the warning if you trust the source of the application.

## Install and run from source

**Requirements**
- macOS; Apple silicon recommended for local MLX workflows.
- Node.js 18+
- Python 3.11+ with `lzma` support.

Clone the repository and launch Forge:

```bash
git clone https://github.com/brennaniwells/Persistent-Forge.git
cd Forge
npm install
npm run setup:python
npm run forge
```

Open **http://127.0.0.1:8765**.

Alternatively, on macOS:

```bash
chmod +x run_forge.command
./run_forge.command
```

## Made by Persistent

Forge is designed and developed by **Persistent**, an independent AI research and development company.

<p align="center">
  <img src="assets/IMG_2806.JPG" alt="Forge × Persistent" width="360" />
</p>

## Information

| Area | Capabilities |
| --- | --- |
| **Training** | MLX-LM LoRA, DoRA, full fine-tuning, and remote CUDA LoRA |
| **Vision** | Vision model workflows and Vision Builder |
| **MoE** | Mixture-of-Experts model construction with MoE Builder |
| **MIC** | Mass Information Cluster Training for training models from randomly initialized weights using clustered corpus data |
| **Data** | JSONL, JSON, CSV, TSV, Parquet, Arrow IPC, and Feather |
| **Inference** | MLX, Transformers, Ollama, and OpenAI-compatible endpoints |
| **Evaluation** | Knowledge, reasoning, math, vision, and code benchmarks; PDF reports with SHA-256 integrity stamps |
| **Export** | MLX, GGUF, Hugging Face, and experimental Forge Ternary |

## Feature comparison

<p align="center">
  <img src="assets/ftcomp.jpeg" alt="Forge feature comparison" width="100%" />
</p>

## Updating

To update a source installation, pull the latest changes from `main`, refresh dependencies, and restart Forge:

```bash
git pull origin main
npm install
npm run setup:python
npm run forge
```

Useful checks:

```bash
python3 -m unittest discover -s tests -v
npm run check
```

Forge's local workspace data is stored in `forge-data/`. Training and export support varies by model architecture and runtime. Experimental Forge Ternary files are not standard MLX-LM or Transformers checkpoints.

Report bugs and feature requests through [GitHub Issues](https://github.com/brennaniwells/Persistent-Forge/issues).

---

<p align="center">
  <img src="assets/IMG_2853.PNG" alt="Forge" width="100%" />
  <br /><br />
  **Contact:** [persistent_ai@icloud.com](mailto:persistent_ai@icloud.com)
</p>

"""FMT (Full Model Training): build a literal, randomly initialised model from a kernel.

A kernel is any model whose architecture the new model should have: a local folder or a
Hugging Face model ID. Only its config.json and tokenizer files are read. Its weights are never
loaded, so the output has learned nothing; continued pretraining (CPT) on raw text then trains it
from scratch.

Usage:  python fmt_init.py KERNEL OUTPUT_DIR [--seed N] [--std 0.02]

Needs mlx and mlx-lm, the same environment Forge trains in. The top of this module imports only
the standard library, so the server can read the shared constants without loading MLX.
"""
from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

# Files that define a model besides its weights. Copied from the kernel; weights are never copied.
MODEL_SUPPORT_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "tiktoken.model",
)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "vocab.json", "tiktoken.model")
# Describe a quantized checkpoint. A scratch model holds float weights, so these are removed.
QUANTIZATION_KEYS = ("quantization", "quantization_config")
# Learning-rate ceiling for FMT. Random weights need far larger steps than the 0.00005 cap
# that protects a pretrained model from forgetting.
FMT_MAX_LEARNING_RATE = 0.01
FORMAT_TAG = "forge-fmt-scratch-v1"


def resolve_kernel(kernel: str) -> Path:
    """Return a local folder for the kernel, downloading only its small support files if needed."""
    local = Path(kernel).expanduser()
    if local.is_dir():
        return local.resolve()
    if kernel.startswith(("/", "~", "./", "../")) or local.exists():
        raise FileNotFoundError(f"Kernel folder not found: {kernel}")
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=kernel, allow_patterns=list(MODEL_SUPPORT_FILES)))


def model_classes(config: dict[str, Any]) -> tuple[Any, Any]:
    """Return (Model, ModelArgs) for the config's architecture, as mlx-lm defines them."""
    try:
        from mlx_lm.utils import _get_classes

        return _get_classes(config)
    except ImportError:
        pass
    module = importlib.import_module("mlx_lm.models." + str(config["model_type"]))
    return module.Model, module.ModelArgs


def initialise(config: dict[str, Any], seed: int, std: float) -> Any:
    """Build the architecture with random weights: normal(0, std) for every matrix.

    Matrices are the 2-D weights (linear layers and embeddings). Norms, biases and other tensors
    keep the framework's own initial values.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    model_class, args_class = model_classes(config)
    model = model_class(args_class.from_dict(config))
    mx.random.seed(seed)
    fresh = []
    for name, value in tree_flatten(model.parameters()):
        if name.endswith("weight") and value.ndim == 2:
            fresh.append((name, (mx.random.normal(value.shape) * std).astype(value.dtype)))
    if fresh:
        model.update(tree_unflatten(fresh))
    return model


def build(kernel: str, output: Path, seed: int = 0, std: float = 0.02) -> int:
    """Write a scratch model folder (config, tokenizer, random float weights). Returns the parameter count."""
    if not 0 < std <= 1:
        raise ValueError("std must be greater than 0 and at most 1.")
    kernel_dir = resolve_kernel(kernel)
    config = json.loads((kernel_dir / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not config.get("model_type"):
        raise ValueError("The kernel's config.json does not name a model_type.")
    if not any((kernel_dir / name).is_file() for name in TOKENIZER_FILES):
        raise ValueError("The kernel has no tokenizer files, so the scratch model cannot be trained.")
    if output.exists():
        raise FileExistsError(f"{output} already exists.")
    for key in QUANTIZATION_KEYS:
        config.pop(key, None)

    import mlx.core as mx
    from mlx.utils import tree_flatten

    output.mkdir(parents=True)
    try:
        model = initialise(config, seed, std)
        weights = dict(tree_flatten(model.parameters()))
        mx.save_safetensors(str(output / "model.safetensors"), weights, metadata={"format": "mlx"})
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for name in MODEL_SUPPORT_FILES:
            if name != "config.json" and (kernel_dir / name).is_file():
                shutil.copy2(kernel_dir / name, output / name)
        parameters = sum(int(value.size) for value in weights.values())
        manifest = {
            "format": FORMAT_TAG,
            "kernel": kernel,
            "model_type": config["model_type"],
            "seed": seed,
            "init": "normal(0, " + str(std) + ") for 2-D weights; framework defaults otherwise",
            "parameters": parameters,
            "trained": False,
        }
        (output / "fmt_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        # Remove the half-written folder so a retry is not blocked by FileExistsError.
        shutil.rmtree(output, ignore_errors=True)
        raise
    return parameters


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a randomly initialised FMT model from a kernel.")
    parser.add_argument("kernel", help="Local model folder or Hugging Face model ID that defines the architecture.")
    parser.add_argument("output", type=Path, help="New folder to create. It must not exist.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--std", type=float, default=0.02)
    args = parser.parse_args(argv)
    parameters = build(args.kernel, args.output, seed=args.seed, std=args.std)
    print(f"FMT: initialised {parameters} parameters from {args.kernel}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # one readable line for the server to report
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)

"""Convert a pretrained Hugging Face model without running a training job.

Forge supports direct MLX conversion, optional MLX weight quantization, GGUF
export for architectures supported by MLX-LM, Hugging Face publishing, and its
experimental packed-ternary storage artifact.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def progress(value: int, message: str) -> None:
    print(f"FORGE_PROGRESS {value} {message}", flush=True)


def read_config(model_path: Path) -> dict[str, Any]:
    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise ValueError("The source model directory is missing config.json.")
    try:
        value = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("The source model config.json is unreadable.") from exc
    if not isinstance(value, dict):
        raise ValueError("The source model config.json must contain an object.")
    return value


def run_mlx_convert(source: str, destination: Path, quantize: bool) -> None:
    command = [
        sys.executable, "-m", "mlx_lm.convert",
        "--hf-path", source,
        "--mlx-path", str(destination),
    ]
    if quantize:
        command.append("--quantize")
    subprocess.run(command, check=True)


def export_gguf(mlx_dir: Path, destination: Path) -> None:
    """Export an MLX model to GGUF through MLX-LM's supported converter."""
    try:
        from mlx.utils import tree_flatten
        from mlx_lm.gguf import convert_to_gguf
        from mlx_lm.utils import dequantize_model, load
    except ImportError as exc:
        raise RuntimeError("GGUF conversion requires Forge's MLX-LM dependencies.") from exc

    model, _tokenizer, config = load(str(mlx_dir), return_config=True)
    model_type = str(config.get("model_type", ""))
    if model_type not in {"llama", "mixtral", "mistral"}:
        raise ValueError(
            f"MLX-LM GGUF export does not support model_type '{model_type}'. "
            "Supported types are llama, mixtral, and mistral."
        )

    if config.get("quantization") or config.get("quantization_config"):
        print("Dequantizing MLX weights before GGUF export.", flush=True)
        model = dequantize_model(model)
        config.pop("quantization", None)
        config.pop("quantization_config", None)

    if not (mlx_dir / "tokenizer.json").is_file():
        raise ValueError("The converted MLX model is missing tokenizer.json; GGUF export cannot continue.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"GGUF destination already exists: {destination}")
    weights = dict(tree_flatten(model.parameters()))
    convert_to_gguf(mlx_dir, weights, config, str(destination))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a pretrained model directly in Forge.")
    parser.add_argument("--model", required=True, help="Local source model directory or cached HF snapshot.")
    parser.add_argument("--source-id", required=True, help="Original model ID or source path for metadata.")
    parser.add_argument("--format", required=True, choices=("mlx", "gguf", "huggingface", "ternary", "ternary_mlx"))
    parser.add_argument("--save-path", required=True, help="Final output directory or GGUF file.")
    parser.add_argument("--working-path", default=None, help="Temporary/intermediate MLX output directory.")
    parser.add_argument("--repo-id", default=None, help="Destination HF repository for publish operations.")
    parser.add_argument("--quantize-mlx", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--group-size", type=int, choices=(64, 128, 256), default=128)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--threshold-mode", choices=("auto", "fixed"), default="auto")
    parser.add_argument("--preserve-embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preserve-vision", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = Path(args.model).expanduser().resolve()
    if not source.is_dir():
        raise ValueError("The source model is not downloaded or is not a directory.")
    source_config = read_config(source)
    print("Source checkpoint: " + str(args.source_id), flush=True)
    output = Path(args.save_path).expanduser().resolve()
    working = Path(args.working_path).expanduser().resolve() if args.working_path else output
    if args.format != "huggingface" and output.exists():
        raise FileExistsError(f"The export destination already exists: {output}")
    if args.format in {"ternary", "ternary_mlx"}:
        # Normalize the source into MLX before ternary packing. The dual export
        # additionally materializes an MLX-readable checkpoint from those same
        # ternary weights while preserving the compact Forge artifact.
        progress(5, "Preparing the source checkpoint for MLX ternary conversion.")
        from ternary_quant import quantize_model_directory, verify_ternary_artifact
        output.parent.mkdir(parents=True, exist_ok=True)
        is_dual_export = args.format == "ternary_mlx"
        if is_dual_export:
            output.mkdir(parents=True, exist_ok=False)
        artifact_output = output / "Ternary" if is_dual_export else output
        with tempfile.TemporaryDirectory(prefix="forge-ternary-mlx-") as temp:
            mlx_source = Path(temp) / "mlx-model"
            progress(10, "Converting the downloaded checkpoint to MLX.")
            run_mlx_convert(str(source), mlx_source, quantize=False)
            if not (mlx_source / "config.json").is_file() or not list(mlx_source.rglob("*.safetensors")):
                raise RuntimeError("MLX conversion finished without producing a usable config.json and safetensors weights.")
            progress(52, "MLX checkpoint ready. Packing ternary weights.")
            report = quantize_model_directory(
                mlx_source,
                artifact_output,
                group_size=args.group_size,
                threshold_factor=args.threshold,
                threshold_mode=args.threshold_mode,
                preserve_embeddings=args.preserve_embeddings,
                preserve_vision=args.preserve_vision,
                log=lambda message: print(message, flush=True),
            )
        verification = verify_ternary_artifact(artifact_output)
        if not verification.get("valid"):
            raise RuntimeError("Forge Ternary output did not pass artifact verification.")
        if not verification.get("quantized_matrices"):
            raise RuntimeError(
                "Ternary conversion produced no quantized weight matrices. "
                "The selected architecture or checkpoint layout is not supported by the current packer."
            )
        result = {
            "artifact_bytes": report.get("artifact_bytes"),
            "quantized_parameters": report.get("quantized_parameters"),
            "quantized_matrices": report.get("quantized_matrices"),
            "verification": verification,
        }
        if is_dual_export:
            progress(80, "Rebuilding an MLX-compatible checkpoint from the ternary weights.")
            from ternary_runtime import materialize_ternary_model
            mlx_output = output / "MLX"
            mlx_report = materialize_ternary_model(artifact_output, mlx_output)
            (output / "README.md").write_text(
                "# Forge Ternary + MLX export\\n\\n"
                "This bundle contains two representations of the same ternary-quantized model:\\n\\n"
                "- `Ternary/`: compact Forge packed-ternary artifact.\\n"
                "- `MLX/`: MLX-readable safetensors checkpoint reconstructed from the ternary weights.\\n\\n"
                "The MLX checkpoint stores reconstructed ternary-valued weights in their source tensor dtype. "
                "It is intended for MLX compatibility; it does not retain the packed ternary artifact's storage savings. "
                "Use the `Ternary/` folder when you need the compact Forge representation.\\n",
                encoding="utf-8",
            )
            result["mlx_model_path"] = str(mlx_output)
            result["mlx_weight_bytes"] = mlx_report.get("weight_bytes")
        print("FORGE_RESULT " + json.dumps(result, separators=(",", ":")), flush=True)
        progress(100, "Verified Forge Ternary + MLX bundle saved to " + str(output) if is_dual_export else "Verified Forge Ternary artifact saved to " + str(output))
        return 0

    working.parent.mkdir(parents=True, exist_ok=True)
    progress(8, "Converting the pretrained checkpoint to MLX.")
    # MLX-LM's converter accepts both local Hugging Face snapshots and compatible
    # MLX model folders. The optional quantize flag is applied only when asked.
    quantize = bool(args.quantize_mlx and not (source_config.get("quantization") or source_config.get("quantization_config")))
    run_mlx_convert(
        str(source),
        working,
        quantize=quantize,
    )

    if args.format == "mlx":
        if output != working:
            # The direct MLX conversion wrote to the selected output path.
            raise RuntimeError("Internal MLX destination mismatch.")
        progress(100, "MLX model saved to " + str(output))
        return 0

    if args.format == "huggingface":
        if not args.repo_id:
            raise ValueError("Provide the Hugging Face destination repository.")
        progress(100, "Converted MLX model is ready for metadata finalization and Hugging Face publishing to " + args.repo_id)
        return 0

    if args.format == "gguf":
        progress(72, "Converting supported MLX weights to GGUF.")
        export_gguf(working, output)
        progress(100, "GGUF model saved to " + str(output))
        return 0

    raise ValueError("Unsupported direct export format.")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print("Model conversion process failed with exit code " + str(exc.returncode) + ".", file=sys.stderr, flush=True)
        raise SystemExit(exc.returncode or 1)
    except Exception as exc:
        print("Direct model export failed: " + (str(exc) or exc.__class__.__name__), file=sys.stderr, flush=True)
        raise SystemExit(1)

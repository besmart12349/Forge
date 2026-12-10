"""Fuse a local MLX or MLX-VLM adapter, then create a Forge packed-ternary export."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from ternary_quant import quantize_model_directory, verify_ternary_artifact


def _is_mlx_vlm_checkpoint(model_path: str | Path) -> bool:
    path = Path(model_path).expanduser()
    config_path = path / "config.json" if path.is_dir() else None
    if not config_path or not config_path.is_file():
        return False
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    model_type = str(config.get("model_type") or "").lower()
    architectures = " ".join(str(item) for item in config.get("architectures", [])).lower()
    markers = ("mistral3", "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "llava",
               "gemma3", "paligemma", "idefics", "smolvlm", "pixtral",
               "internvl", "minicpmv", "vision")
    return any(marker in model_type or marker in architectures for marker in markers) or bool(config.get("vision_config"))


def fuse_adapter(model_path: str, adapter_path: str, fused_path: Path) -> str:
    """Fuse through the model's native MLX backend and return the backend label."""
    if _is_mlx_vlm_checkpoint(model_path):
        try:
            from mlx_vlm import load
            from mlx_vlm.export import export_model
        except ImportError as exc:
            raise RuntimeError("This architecture needs MLX-VLM export support. Install or update mlx-vlm in Forge's Python environment.") from exc
        model, processor = load(model_path, adapter_path=adapter_path)
        export_model(
            model, processor, fused_path,
            model_path=model_path, quantize=False,
        )
        return "MLX-VLM"
    command = [
        sys.executable, "-m", "mlx_lm", "fuse",
        "--model", model_path,
        "--adapter-path", adapter_path,
        "--save-path", str(fused_path),
    ]
    subprocess.run(command, check=True)
    return "MLX-LM"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a trained MLX adapter in Forge's experimental ternary format.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--save-path", required=True)
    parser.add_argument("--group-size", type=int, choices=(64, 128, 256), default=128)
    parser.add_argument("--threshold", type=float, default=0.7, help="Fixed threshold factor; used only when --threshold-mode=fixed.")
    parser.add_argument("--threshold-mode", choices=("auto", "fixed"), default="auto", help="Auto calibrates a separate MSE-minimizing threshold for each group.")
    parser.add_argument("--preserve-embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quantize-vision", action="store_true", help="Allow vision/image matrices to be ternarized.")
    parser.add_argument("--mlx-output-path", default=None, help="Optional path for an MLX-readable reconstruction of the packed ternary weights.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    destination = Path(args.save_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    print("FORGE_PROGRESS 5 Fusing the trained adapter with its architecture-native exporter.", flush=True)
    with tempfile.TemporaryDirectory(prefix="forge-ternary-") as temp:
        fused = Path(temp) / "fused"
        backend = fuse_adapter(args.model, args.adapter_path, fused)
        print("Adapter fused with " + backend + ".", flush=True)
        print("FORGE_PROGRESS 55 Packing ternary weights by shard.", flush=True)
        report = quantize_model_directory(
            fused,
            destination,
            group_size=args.group_size,
            threshold_factor=args.threshold,
            threshold_mode=args.threshold_mode,
            preserve_embeddings=args.preserve_embeddings,
            preserve_vision=not args.quantize_vision,
        )
        verification = verify_ternary_artifact(destination)
    result = {
        "artifact_path": str(destination),
        "artifact_bytes": report["artifact_bytes"],
        "quantized_matrices": report["quantized_matrices"],
        "quantized_parameters": report["quantized_parameters"],
        "verification": verification,
    }
    if args.mlx_output_path:
        mlx_output = Path(args.mlx_output_path).expanduser().resolve()
        print("FORGE_PROGRESS 80 Rebuilding an MLX-compatible checkpoint from the ternary weights.", flush=True)
        from ternary_runtime import materialize_ternary_model
        mlx_report = materialize_ternary_model(destination, mlx_output)
        bundle_root = destination.parent
        (bundle_root / "README.md").write_text(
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
        result["mlx_weight_bytes"] = mlx_report["weight_bytes"]
    print("FORGE_RESULT " + json.dumps(result, separators=(",", ":")), flush=True)
    print("FORGE_TERNARY_REPORT " + str(report["artifact_bytes"]) + " bytes", flush=True)
    print("FORGE_TERNARY_VERIFIED " + json.dumps(verification, separators=(",", ":")), flush=True)
    print("FORGE_PROGRESS 100 Forge Ternary export bundle saved to " + str(destination.parent if args.mlx_output_path else destination), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print("Adapter fusion failed with exit code " + str(exc.returncode) + ".", file=sys.stderr, flush=True)
        raise SystemExit(exc.returncode or 1)
    except Exception as exc:
        print("Ternary export failed: " + str(exc), file=sys.stderr, flush=True)
        raise SystemExit(1)

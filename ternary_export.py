"""Fuse a local MLX adapter, then create a Forge packed-ternary export."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from ternary_quant import quantize_model_directory, verify_ternary_artifact


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a fused MLX model in Forge's experimental ternary format.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--save-path", required=True)
    parser.add_argument("--group-size", type=int, choices=(64, 128, 256), default=128)
    parser.add_argument("--threshold", type=float, default=0.7, help="Fixed threshold factor; used only when --threshold-mode=fixed.")
    parser.add_argument("--threshold-mode", choices=("auto", "fixed"), default="auto", help="Auto calibrates a separate MSE-minimizing threshold for each group.")
    parser.add_argument("--preserve-embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quantize-vision", action="store_true", help="Allow vision/image matrices to be ternarized.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    destination = Path(args.save_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    print("FORGE_PROGRESS 5 Fusing the trained adapter into the base model.", flush=True)
    with tempfile.TemporaryDirectory(prefix="forge-ternary-") as temp:
        fused = Path(temp) / "fused"
        command = [
            sys.executable, "-m", "mlx_lm", "fuse",
            "--model", args.model,
            "--adapter-path", args.adapter_path,
            "--save-path", str(fused),
        ]
        print("Running MLX-LM adapter fusion.", flush=True)
        subprocess.run(command, check=True)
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
    print("FORGE_PROGRESS 100 Forge Ternary artifact saved to " + str(destination), flush=True)
    print("FORGE_TERNARY_REPORT " + str(report["artifact_bytes"]) + " bytes", flush=True)
    print("FORGE_TERNARY_VERIFIED " + json.dumps(verification, separators=(",", ":")), flush=True)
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

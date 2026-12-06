"""Fuse an MLX adapter, dequantize it, then write a stock-MLX ternary checkpoint."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from ternary_mlx import export_ternary_mlx_directory


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse an adapter and export a standard MLX checkpoint with ternary weights.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--working-path", required=True, help="Temporary dequantized fused MLX model directory.")
    parser.add_argument("--save-path", required=True)
    parser.add_argument("--group-size", type=int, choices=(64, 128, 256), default=128)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--threshold-mode", choices=("auto", "fixed"), default="auto")
    parser.add_argument("--preserve-embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preserve-vision", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    working = Path(args.working_path).expanduser().resolve()
    destination = Path(args.save_path).expanduser().resolve()
    if working == destination or working.exists() or (
        destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
    ):
        raise ValueError("Choose unused, separate temporary and output directories.")
    working.parent.mkdir(parents=True, exist_ok=True)
    print("FORGE_PROGRESS 5 Fusing the trained adapter and dequantizing MLX weights.", flush=True)
    command = [
        sys.executable, "-m", "mlx_lm", "fuse",
        "--model", args.model,
        "--adapter-path", args.adapter_path,
        "--save-path", str(working),
        "--dequantize",
    ]
    try:
        subprocess.run(command, check=True)
        print("FORGE_PROGRESS 55 Ternarizing fused model weights into standard MLX shards.", flush=True)
        report = export_ternary_mlx_directory(
            working,
            destination,
            group_size=args.group_size,
            threshold_factor=args.threshold,
            threshold_mode=args.threshold_mode,
            preserve_embeddings=args.preserve_embeddings,
            preserve_vision=args.preserve_vision,
        )
        print("FORGE_RESULT " + __import__("json").dumps(report, separators=(",", ":")), flush=True)
        print("FORGE_PROGRESS 100 Verified stock-MLX ternary model saved to " + str(destination), flush=True)
        return 0
    finally:
        shutil.rmtree(working, ignore_errors=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print("Ternary MLX fusion failed with exit code " + str(exc.returncode) + ".", file=sys.stderr, flush=True)
        raise SystemExit(exc.returncode or 1)
    except Exception as exc:
        print("Ternary MLX export failed: " + (str(exc) or exc.__class__.__name__), file=sys.stderr, flush=True)
        raise SystemExit(1)

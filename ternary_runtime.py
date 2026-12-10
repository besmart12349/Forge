"""Temporary MLX checkpoint materialization for Forge Ternary v2 benchmarks.

Forge Ternary is a storage format, not an inference runtime. This module
reconstructs a standard safetensors checkpoint in the evaluation workspace,
leaving the user's exported artifact untouched. It streams tensor payloads
to disk and only expands one ternary matrix at a time.
"""
from __future__ import annotations

import json
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ternary_quant import dequantize_weight, verify_ternary_artifact


_SAFE_DTYPES = {
    "float16": "F16", "float32": "F32", "float64": "F64",
    "int8": "I8", "int16": "I16", "int32": "I32", "int64": "I64",
    "uint8": "U8", "uint16": "U16", "uint32": "U32", "uint64": "U64",
    "bool": "BOOL", "bfloat16": "BF16",
}


def _numpy_dtype(value: str) -> np.dtype:
    if str(value).lower() == "bfloat16":
        try:
            import ml_dtypes
        except ImportError as exc:
            raise RuntimeError("Ternary BF16 reconstruction requires ml_dtypes in Forge's Python environment.") from exc
        return np.dtype(ml_dtypes.bfloat16)
    try:
        dtype = np.dtype(value)
    except TypeError as exc:
        raise ValueError("Unsupported tensor dtype in Forge Ternary manifest: " + str(value)) from exc
    if dtype.name not in _SAFE_DTYPES:
        raise ValueError("Safetensors export does not support reconstructed dtype " + dtype.name + ".")
    return dtype


def _read_array(payload: np.memmap, descriptor: dict[str, Any]) -> np.ndarray:
    dtype = np.dtype(descriptor["dtype"])
    shape = tuple(int(dim) for dim in descriptor["shape"])
    offset, size = int(descriptor["offset"]), int(descriptor["nbytes"])
    return np.frombuffer(payload, dtype=dtype, count=int(np.prod(shape, dtype=np.int64)) if shape else 1,
                         offset=offset).reshape(shape)


def materialize_ternary_model(artifact_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Rebuild a standard single-shard safetensors model for local evaluation.

    This path intentionally rejects artifacts containing preserved source
    quantization metadata: those tensors need their original quantization
    scheme restored, rather than being silently misinterpreted as dense.
    """
    root = Path(artifact_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    verification = verify_ternary_artifact(root)
    manifest = json.loads((root / "forge_ternary.json").read_text(encoding="utf-8"))
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if manifest.get("source_quantization") or config.get("quantization") or config.get("quantization_config"):
        raise ValueError("This Ternary artifact originated from a quantized checkpoint. Forge cannot safely reconstruct its original quantization metadata yet.")
    tensor_map = manifest["tensor_map"]
    if any(entry.get("source_quantization") for entry in tensor_map.values() if isinstance(entry, dict)):
        raise ValueError("This Ternary artifact contains preserved quantized tensors and cannot yet be reconstructed safely.")
    if output == root or root in output.parents or output in root.parents:
        raise ValueError("The temporary evaluation workspace must be separate from the exported artifact.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("The temporary evaluation workspace is not empty.")
    output.mkdir(parents=True, exist_ok=True)
    required_bytes = int(manifest.get("original_weight_bytes") or 0)
    free_bytes = shutil.disk_usage(output.parent).free
    if required_bytes and free_bytes < int(required_bytes * 1.10):
        raise RuntimeError(
            "Not enough free disk space to prepare this Ternary model for benchmarking. "
            f"Need approximately {required_bytes / (1024 ** 3):.2f} GiB plus 10% headroom; "
            f"only {free_bytes / (1024 ** 3):.2f} GiB is available."
        )

    data_path = root / manifest["data_file"]
    payload = np.memmap(data_path, mode="r", dtype=np.uint8)
    header: dict[str, Any] = {}
    offset = 0
    with tempfile.TemporaryFile() as raw:
        for name, entry in tensor_map.items():
            kind = entry.get("kind")
            if kind == "preserved":
                descriptor = entry["storage"]
                dtype = _numpy_dtype(entry.get("dtype") or descriptor["dtype"])
                shape = tuple(int(dim) for dim in entry.get("shape") or descriptor["shape"])
                count = int(np.prod(shape, dtype=np.int64)) if shape else 1
                nbytes = int(descriptor["nbytes"])
                start = int(descriptor["offset"])
                raw.write(memoryview(payload[start:start + nbytes]))
            elif kind == "ternary":
                codes = _read_array(payload, entry["codes_storage"])
                scales = _read_array(payload, entry["scales_storage"])
                values = dequantize_weight(codes, scales, tuple(entry["shape"]), int(entry["group_size"]))
                dtype = _numpy_dtype(entry["source_dtype"])
                values = values.astype(dtype, copy=False)
                shape = tuple(int(dim) for dim in values.shape)
                raw.write(memoryview(np.ascontiguousarray(values)).cast("B"))
                nbytes = int(values.nbytes)
                del values, codes, scales
            else:
                raise ValueError("Unknown tensor kind in Forge Ternary manifest: " + str(kind))
            header[name] = {
                "dtype": _SAFE_DTYPES[dtype.name],
                "shape": list(shape),
                "data_offsets": [offset, offset + nbytes],
            }
            offset += nbytes

        raw.flush()
        raw.seek(0)
        header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        # Safetensors headers are padded with spaces to an 8-byte boundary.
        header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)
        with (output / "model.safetensors").open("wb") as target:
            target.write(struct.pack("<Q", len(header_bytes)))
            target.write(header_bytes)
            shutil.copyfileobj(raw, target, length=8 * 1024 * 1024)

    for source in root.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(root)
        if relative.name in {"weights.forgebin", "forge_ternary.json", "README.txt", "config.json"}:
            continue
        if source.suffix == ".safetensors" or source.name.endswith(".safetensors.index.json"):
            continue
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    config.pop("forge_ternary", None)
    (output / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    del payload
    return {
        "model_path": str(output),
        "tensor_count": len(header),
        "weight_bytes": (output / "model.safetensors").stat().st_size,
        "source_format": manifest.get("format"),
        "verification": verification,
    }

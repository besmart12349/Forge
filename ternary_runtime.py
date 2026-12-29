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
    count = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if count * dtype.itemsize != size:
        raise ValueError("Ternary tensor byte size does not match its shape and dtype.")
    return np.frombuffer(payload, dtype=dtype, count=count, offset=offset).reshape(shape)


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
    if config.get("quantization") or config.get("quantization_config"):
        raise ValueError("The Ternary artifact config still contains source quantization metadata. Re-export it with a current Forge build.")
    tensor_map = manifest["tensor_map"]
    # Matrices already converted to ternary can be reconstructed directly. Any
    # preserved MLX-packed layers (usually protected embeddings/output heads)
    # are dequantized here so the resulting MLX folder is a dense, loadable model.
    preserved_quantized = {
        name: entry for name, entry in tensor_map.items()
        if isinstance(entry, dict) and entry.get("kind") == "preserved"
        and entry.get("source_quantization") and name.endswith(".weight")
    }
    skipped_quantization_tensors: set[str] = set()
    for name in preserved_quantized:
        prefix = name[:-len(".weight")]
        skipped_quantization_tensors.add(prefix + ".scales")
        skipped_quantization_tensors.add(prefix + ".biases")
    if any(name not in tensor_map for name in skipped_quantization_tensors if not name.endswith(".biases")):
        raise ValueError("A preserved MLX-quantized weight is missing its companion scales tensor.")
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
        mx = None
        if preserved_quantized:
            try:
                import mlx.core as mx
            except ImportError as exc:
                raise RuntimeError("Rebuilding preserved MLX-quantized tensors requires MLX in Forge's Python environment.") from exc
        for name, entry in tensor_map.items():
            if name in skipped_quantization_tensors:
                continue
            kind = entry.get("kind")
            if kind == "preserved":
                descriptor = entry["storage"]
                source_quant = entry.get("source_quantization")
                if source_quant:
                    if not name.endswith(".weight"):
                        raise ValueError("Unexpected preserved quantization metadata on a non-weight tensor: " + name)
                    prefix = name[:-len(".weight")]
                    scales_name, biases_name = prefix + ".scales", prefix + ".biases"
                    scales_entry = tensor_map.get(scales_name)
                    biases_entry = tensor_map.get(biases_name)
                    if not isinstance(scales_entry, dict) or scales_entry.get("kind") != "preserved":
                        raise ValueError("A preserved MLX-quantized weight is missing its scales tensor: " + name)
                    if biases_entry is not None and biases_entry.get("kind") != "preserved":
                        raise ValueError("A preserved MLX-quantized weight has an invalid biases tensor: " + name)
                    bits = int(source_quant.get("bits") or 0)
                    group_size = int(source_quant.get("group_size") or 0)
                    mode = str(source_quant.get("mode") or "affine")
                    if bits not in (2, 4, 8) or group_size < 1 or mode not in {"affine", "mxfp4", "mxfp8", "nvfp4"}:
                        raise ValueError("Unsupported source MLX quantization metadata on " + name + ".")
                    packed = _read_array(payload, descriptor)
                    scales = _read_array(payload, scales_entry["storage"])
                    biases = _read_array(payload, biases_entry["storage"]) if biases_entry else None
                    dense = mx.dequantize(
                        mx.array(packed),
                        mx.array(scales),
                        mx.array(biases) if biases is not None else None,
                        group_size=group_size,
                        bits=bits,
                        mode=mode,
                    )
                    values = np.asarray(dense.astype(mx.float16))
                    dtype = np.dtype(np.float16)
                    shape = tuple(int(dim) for dim in entry.get("shape") or values.shape)
                    if tuple(values.shape) != shape:
                        raise ValueError("Dequantized tensor shape does not match the Ternary manifest for " + name + ".")
                    raw.write(np.ascontiguousarray(values).reshape(-1).view(np.uint8))
                    nbytes = int(values.nbytes)
                    del packed, scales, biases, dense, values
                else:
                    dtype = _numpy_dtype(entry.get("dtype") or descriptor["dtype"])
                    shape = tuple(int(dim) for dim in entry.get("stored_shape") or descriptor["shape"])
                    nbytes = int(descriptor["nbytes"])
                    start = int(descriptor["offset"])
                    raw.write(memoryview(payload[start:start + nbytes]))
            elif kind == "ternary":
                codes = _read_array(payload, entry["codes_storage"])
                scales = _read_array(payload, entry["scales_storage"])
                values = dequantize_weight(
                    codes, scales, tuple(entry["shape"]), int(entry["group_size"]),
                    scale_exponent=int(entry.get("scale_exponent", 0)),
                )
                # MLX's packed source weights are dequantized to dense float16
                # before ternarization, so their reconstructed weights use F16.
                dtype = np.dtype(np.float16) if entry.get("source_quantization") else _numpy_dtype(entry["source_dtype"])
                values = values.astype(dtype, copy=False)
                shape = tuple(int(dim) for dim in values.shape)
                raw.write(np.ascontiguousarray(values).reshape(-1).view(np.uint8))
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

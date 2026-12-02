"""Forge's experimental packed ternary checkpoint format.

This is a storage format, not a standard MLX/Hugging Face checkpoint. It stores
eligible matrix weights as 2-bit ternary codes (-1, 0, +1) plus one FP16 scale
per group. A native MLX ternary linear layer/loader is a separate feature.
"""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_NAME = "forge-ternary-v1"
PROTECTED_ALWAYS = ("norm", "bias")
PROTECTED_EMBEDDINGS = ("embed", "embedding", "lm_head", "output", "shared")


def pack_ternary_codes(codes: np.ndarray) -> np.ndarray:
    """Pack four 2-bit codes into each byte. 0=-1, 1=0, 2=+1; 3 is reserved."""
    values = np.asarray(codes, dtype=np.uint8).reshape(-1)
    if np.any(values > 2):
        raise ValueError("Ternary codes must be 0, 1, or 2.")
    padding = (-values.size) % 4
    if padding:
        values = np.pad(values, (0, padding), constant_values=1)
    groups = values.reshape(-1, 4).astype(np.uint16)
    packed = groups[:, 0] | (groups[:, 1] << 2) | (groups[:, 2] << 4) | (groups[:, 3] << 6)
    return packed.astype(np.uint8)


def unpack_ternary_codes(packed: np.ndarray, count: int) -> np.ndarray:
    """Unpack 2-bit codes, validating that the reserved code 3 is never present."""
    raw = np.asarray(packed, dtype=np.uint8).reshape(-1).astype(np.uint16)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint16)
    codes = ((raw[:, None] >> shifts[None, :]) & 3).reshape(-1)[:count].astype(np.uint8)
    if np.any(codes > 2):
        raise ValueError("Packed data contains the reserved ternary code 3.")
    return codes


def quantize_weight(
    weight: np.ndarray,
    group_size: int = 128,
    threshold_factor: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Ternarize a matrix by group using threshold_factor * mean(abs(group)).

    Each group's scale is the mean absolute value of its active weights, which
    minimizes squared error for fixed ternary assignments.
    """
    array = np.asarray(weight)
    if array.ndim != 2 or array.dtype.kind != "f":
        raise ValueError("Ternary export accepts floating-point 2D weight matrices only.")
    if group_size not in (64, 128, 256):
        raise ValueError("Group size must be 64, 128, or 256.")
    if not math.isfinite(threshold_factor) or not 0.25 <= threshold_factor <= 1.5:
        raise ValueError("Threshold factor must be between 0.25 and 1.5.")

    flat = array.astype(np.float32, copy=False).reshape(-1)
    group_count = (flat.size + group_size - 1) // group_size
    padded_count = group_count * group_size
    padded = np.zeros(padded_count, dtype=np.float32)
    padded[: flat.size] = flat
    groups = padded.reshape(group_count, group_size)
    absolute = np.abs(groups)
    valid_counts = np.full(group_count, group_size, dtype=np.float32)
    valid_counts[-1] = flat.size - (group_count - 1) * group_size
    means = absolute.sum(axis=1, keepdims=True) / valid_counts[:, None]
    active = (absolute >= (threshold_factor * means)) & (absolute > 0)
    active_counts = active.sum(axis=1)
    sums = np.where(active, absolute, 0.0).sum(axis=1)
    scales = np.divide(sums, active_counts, out=np.zeros_like(sums), where=active_counts > 0)

    signed = np.where(active, np.sign(groups), 0.0)
    codes = np.where(signed < 0, 0, np.where(signed > 0, 2, 1)).astype(np.uint8).reshape(-1)
    return pack_ternary_codes(codes), scales.astype(np.float16), padded_count - flat.size


def dequantize_weight(
    packed: np.ndarray,
    scales: np.ndarray,
    shape: tuple[int, int],
    group_size: int = 128,
) -> np.ndarray:
    """Reference decoder used by tests and future Forge runtime integrations."""
    count = int(shape[0]) * int(shape[1])
    padded_count = ((count + group_size - 1) // group_size) * group_size
    codes = unpack_ternary_codes(packed, padded_count)
    levels = np.where(codes == 0, -1.0, np.where(codes == 2, 1.0, 0.0)).astype(np.float32)
    repeated_scales = np.repeat(np.asarray(scales, dtype=np.float32), group_size)
    return (levels * repeated_scales)[:count].reshape(shape)


def _quantizable_name(
    key: str,
    preserve_embeddings: bool = True,
    preserve_vision: bool = True,
) -> bool:
    lower = key.lower()
    if any(token in lower for token in PROTECTED_ALWAYS):
        return False
    if preserve_embeddings and any(token in lower for token in PROTECTED_EMBEDDINGS):
        return False
    if preserve_vision and any(token in lower for token in ("vision", "visual", "image", "projector", "connector")):
        return False
    return lower.endswith("weight")


def should_quantize_weight(
    key: str,
    array: Any,
    preserve_embeddings: bool = True,
    preserve_vision: bool = True,
) -> bool:
    """Select dense floating-point matrix weights; keep norms/biases and optionally embeddings/head."""
    shape = getattr(array, "shape", ())
    dtype_name = str(getattr(array, "dtype", "")).lower()
    return (
        len(shape) == 2
        and _quantizable_name(key, preserve_embeddings, preserve_vision)
        and "float" in dtype_name
    )


def _copy_non_weight_files(source: Path, destination: Path) -> None:
    for root, dirs, files in os.walk(source):
        root_path = Path(root)
        relative = root_path.relative_to(source)
        dirs[:] = [name for name in dirs if name not in (".git", "__pycache__")]
        target_dir = destination / relative
        target_dir.mkdir(parents=True, exist_ok=True)
        for filename in files:
            if filename.endswith(".safetensors") or filename.endswith(".safetensors.index.json"):
                continue
            shutil.copy2(root_path / filename, target_dir / filename)


def quantize_model_directory(
    source_dir: str | Path,
    output_dir: str | Path,
    group_size: int = 128,
    threshold_factor: float = 0.7,
    preserve_embeddings: bool = True,
    preserve_vision: bool = True,
    log=print,
) -> dict[str, Any]:
    """Convert a fused MLX-LM directory into a Forge Ternary artifact, shard by shard.

    Full-precision tensors are quantized directly. Standard MLX quantized
    tensors are dequantized one matrix at a time using config.json parameters,
    then ternarized. Embeddings, output heads, norms, biases, and other
    protected tensors retain their original representation.
    """
    try:
        import mlx.core as mx
    except Exception as exc:
        raise RuntimeError("Forge Ternary export requires Apple MLX in Forge's Python environment.") from exc

    source = Path(source_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not source.is_dir():
        raise ValueError("The fused model directory does not exist.")
    config_path = source / "config.json"
    if not config_path.is_file():
        raise ValueError("The fused model is missing config.json.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    quant_config = config.get("quantization") or config.get("quantization_config") or {}
    if not isinstance(quant_config, dict):
        raise ValueError("The source model has an unsupported quantization configuration.")
    q_group = int(quant_config["group_size"]) if quant_config and quant_config.get("group_size") is not None else None
    q_bits = int(quant_config["bits"]) if quant_config and quant_config.get("bits") is not None else None
    q_mode = str(quant_config.get("mode", "affine")) if quant_config else "affine"

    shards = sorted(source.rglob("*.safetensors"))
    if not shards:
        raise ValueError("No safetensors weight files were found in the fused model.")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("The ternary output directory already exists and is not empty.")
    destination.mkdir(parents=True, exist_ok=True)
    _copy_non_weight_files(source, destination)
    # The output shard no longer follows MLX's affine/4-bit quantization
    # contract. Keep the architecture/tokenizer config, but identify the custom
    # packed format in its own metadata instead of leaving a stale quantization
    # block that would misdescribe the tensors.
    output_config = dict(config)
    output_config.pop("quantization", None)
    output_config.pop("quantization_config", None)
    output_config["forge_ternary"] = {"format": FORMAT_NAME, "manifest": "forge_ternary.json"}
    (destination / "config.json").write_text(json.dumps(output_config, indent=2), encoding="utf-8")

    tensor_map: dict[str, dict[str, Any]] = {}
    output_shards: list[str] = []
    total_parameters = 0
    quantized_parameters = 0
    original_weight_bytes = 0
    output_weight_bytes = 0
    quantized_source_bytes = 0
    quantized_storage_bytes = 0

    for shard_index, shard in enumerate(shards, 1):
        relative = shard.relative_to(source)
        original_weight_bytes += shard.stat().st_size
        log("Ternary export: reading weight shard " + str(shard_index) + "/" + str(len(shards)) + " (" + relative.name + ").")
        weights = mx.load(str(shard))
        output_weights: dict[str, Any] = {}
        consumed: set[str] = set()
        # Determine which packed side tensors belong to matrices that will be converted.
        ternarized_packed_matrices = set()
        if quant_config:
            for candidate_key, candidate_value in weights.items():
                if candidate_key.endswith(".weight") and len(candidate_value.shape) == 2:
                    candidate_scales = candidate_key[:-len(".weight")] + ".scales"
                    if candidate_scales in weights and _quantizable_name(candidate_key, preserve_embeddings, preserve_vision):
                        ternarized_packed_matrices.add(candidate_key)
        for key, value in weights.items():
            if key in consumed:
                continue
            shape = tuple(int(dim) for dim in value.shape)
            if key.endswith(".scales") or key.endswith(".biases"):
                # Only preserve side tensors when their matrix itself stays quantized.
                prefix = key.rsplit(".", 1)[0]
                owner = prefix + ".weight"
                if owner in ternarized_packed_matrices:
                    continue
                if owner in weights:
                    output_weights[key] = value
                    continue
            if not key.endswith(".weight") or len(shape) != 2:
                output_weights[key] = value
                if not key.endswith((".scales", ".biases")):
                    total_parameters += int(np.prod(shape, dtype=np.int64)) if shape else 1
                continue

            prefix = key[:-len(".weight")]
            scales_key = prefix + ".scales"
            biases_key = prefix + ".biases"
            is_quantized = scales_key in weights
            logical_shape = shape
            dense = value
            if is_quantized:
                if not quant_config:
                    raise ValueError("A packed weight was found without quantization settings in config.json.")
                if q_group is None or q_bits is None:
                    raise ValueError("The source quantization settings are missing group_size or bits.")
                if q_mode not in {"affine", "mxfp4", "mxfp8", "nvfp4"}:
                    raise ValueError("Unsupported source MLX quantization mode: " + q_mode)
                logical_input = shape[-1] * 32 // q_bits
                logical_shape = (shape[0], logical_input)
                if _quantizable_name(key, preserve_embeddings, preserve_vision):
                    biases = weights.get(biases_key)
                    dense = mx.dequantize(
                        value,
                        weights[scales_key],
                        biases,
                        group_size=q_group,
                        bits=q_bits,
                        mode=q_mode,
                    )
                    consumed.add(scales_key)
                    if biases_key in weights:
                        consumed.add(biases_key)

            count = int(np.prod(logical_shape, dtype=np.int64))
            total_parameters += count
            should = _quantizable_name(key, preserve_embeddings, preserve_vision)
            if should and (is_quantized or should_quantize_weight(key, dense, preserve_embeddings, preserve_vision)):
                dense_np = np.asarray(dense.astype(mx.float32))
                packed, scales, padding = quantize_weight(dense_np, group_size, threshold_factor)
                packed_key = key + ".__forge_ternary_codes"
                scales_out_key = key + ".__forge_ternary_scales"
                output_weights[packed_key] = mx.array(packed, dtype=mx.uint8)
                output_weights[scales_out_key] = mx.array(scales, dtype=mx.float16)
                tensor_map[key] = {
                    "codes_key": packed_key,
                    "scales_key": scales_out_key,
                    "shape": list(logical_shape),
                    "source_dtype": str(value.dtype),
                    "source_quantization": {"bits": q_bits, "group_size": q_group, "mode": q_mode} if is_quantized else None,
                    "group_size": group_size,
                    "padding": padding,
                }
                quantized_parameters += count
                quantized_source_bytes += int(np.asarray(value).nbytes)
                if is_quantized:
                    quantized_source_bytes += int(np.asarray(weights[scales_key]).nbytes)
                    if biases_key in weights:
                        quantized_source_bytes += int(np.asarray(weights[biases_key]).nbytes)
                quantized_storage_bytes += packed.nbytes + scales.nbytes
            else:
                output_weights[key] = value
                if is_quantized:
                    output_weights[scales_key] = weights[scales_key]
                    if biases_key in weights:
                        output_weights[biases_key] = weights[biases_key]
                tensor_map[key] = {"preserved": True, "shape": list(logical_shape), "dtype": str(value.dtype)}

        out_relative = relative.with_name(relative.stem + ".ternary.safetensors")
        for source_key in list(tensor_map):
            if source_key in weights:
                tensor_map[source_key]["file"] = str(out_relative)
        out_path = destination / out_relative
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(
            str(out_path),
            output_weights,
            metadata={"format": FORMAT_NAME, "group_size": str(group_size)},
        )
        output_shards.append(str(out_relative))
        output_weight_bytes += out_path.stat().st_size
        del weights, output_weights

    if quantized_parameters == 0:
        shutil.rmtree(destination, ignore_errors=True)
        raise ValueError("No eligible floating-point or supported MLX-quantized matrix weights were found to ternarize.")

    artifact_bytes = sum(path.stat().st_size for path in destination.rglob("*") if path.is_file())
    result = {
        "format": FORMAT_NAME,
        "compatibility": "Forge custom packed format; not directly loadable by standard MLX-LM yet",
        "quantization": "symmetric ternary {-1, 0, +1}",
        "packing": "four 2-bit codes per byte; code 3 reserved",
        "group_size": group_size,
        "threshold_factor": threshold_factor,
        "scale_dtype": "float16",
        "preserve_embeddings_and_output_head": preserve_embeddings,
        "preserve_vision": preserve_vision,
        "always_preserve": ["normalization weights", "biases", "non-matrix tensors"],
        "source_quantization": quant_config or None,
        "total_parameters": total_parameters,
        "quantized_parameters": quantized_parameters,
        "quantized_fraction": round(quantized_parameters / max(1, total_parameters), 6),
        "effective_bits_per_quantized_weight": round(8 * quantized_storage_bytes / max(1, quantized_parameters), 4),
        "quantized_source_bytes": quantized_source_bytes,
        "quantized_storage_bytes": quantized_storage_bytes,
        "original_weight_bytes": original_weight_bytes,
        "output_weight_bytes": output_weight_bytes,
        "artifact_bytes": artifact_bytes,
        "weight_file_savings_percent": round(100 * (1 - output_weight_bytes / max(1, original_weight_bytes)), 2),
        "model_files": output_shards,
        "tensor_map": tensor_map,
    }
    (destination / "forge_ternary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (destination / "README.txt").write_text(
        "Forge Ternary experimental checkpoint\n\n"
        "Weights are stored as packed 2-bit ternary codes plus per-group FP16 scales. "
        "This artifact is not a standard MLX-LM or Transformers checkpoint and cannot "
        "yet be loaded directly for inference. Keep the original model and evaluate "
        "quality before replacing any production checkpoint.\n",
        encoding="utf-8",
    )
    result["artifact_bytes"] = sum(path.stat().st_size for path in destination.rglob("*") if path.is_file())
    (destination / "forge_ternary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log(
        "Ternary export complete: "
        + str(quantized_parameters)
        + " / "
        + str(total_parameters)
        + " parameters quantized; artifact "
        + str(round(result["artifact_bytes"] / (1024 ** 3), 2))
        + " GiB."
    )
    return result

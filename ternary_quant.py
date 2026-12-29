"""Forge's experimental, memory-bounded packed ternary checkpoint format.

Forge Ternary stores eligible matrices as packed 2-bit {-1, 0, +1} codes with
per-group FP16 scales. Version 2 writes tensors sequentially to one binary data
file, so conversion does not retain a full source shard and a second output
shard in RAM at the same time.

This remains a Forge-specific storage artifact, not an MLX-LM or Transformers
checkpoint: a native inference loader is still a separate feature.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_NAME = "forge-ternary-v2"
DATA_FILE = "weights.forgebin"
PROTECTED_ALWAYS = ("norm", "bias")
# Match embedding/output-head modules, not arbitrary substrings. In particular,
# "output" also appears in ordinary attention output projections that should
# remain eligible for quantization.
PROTECTED_EMBEDDING_MODULES = {
    "embed", "embedding", "embeddings", "embed_tokens", "embed_in", "embed_out",
    "word_embeddings", "token_embeddings", "tok_embeddings", "wte", "shared",
}
PROTECTED_OUTPUT_HEAD_MODULES = {
    "lm_head", "output", "output_layer", "output_projection", "embed_out",
}
GROUP_SIZES = (64, 128, 256)
THRESHOLD_MODES = ("auto", "fixed")


_SCAN_CHUNK_BYTES = 1 << 20
_FP16_MAX = 65504.0
_MAX_SCALE_EXPONENT = 120
# Root-level files that metadata finalization rewrites after an export is verified.
_METADATA_SIDECARS = frozenset({"README.md", "forge_model_metadata.json", "config.json"})


def _artifact_payload_bytes(root: Path) -> int:
    """Total bytes of an artifact, excluding the root files that metadata finalization rewrites."""
    total = 0
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if len(relative.parts) == 1 and relative.name in _METADATA_SIDECARS:
            continue
        total += path.stat().st_size
    return total


def _check_ternary_storage(
    handle,
    tensor_name: str,
    codes_desc: dict[str, Any],
    scales_desc: dict[str, Any],
    parameter_count: int,
    padded_count: int,
) -> None:
    """Scan one ternary tensor's packed codes and FP16 scales in bounded chunks."""
    codes_start = int(codes_desc["offset"])
    codes_end = codes_start + int(codes_desc["nbytes"])
    position = codes_start
    while position < codes_end:
        size = min(_SCAN_CHUNK_BYTES, codes_end - position)
        handle.seek(position)
        block = np.frombuffer(handle.read(size), dtype=np.uint8)
        # Code 3 is the only 2-bit slot with both bits set.
        if np.any(block & (block >> 1) & 0x55):
            raise ValueError("Ternary tensor " + tensor_name + " contains the reserved code 3.")
        position += size
    # Padding slots are written as code 1 (zero); anything else means misalignment or corruption.
    tail_byte = parameter_count // 4
    tail_bytes = int(codes_desc["nbytes"]) - tail_byte
    handle.seek(codes_start + tail_byte)
    tail = unpack_ternary_codes(np.frombuffer(handle.read(tail_bytes), dtype=np.uint8), tail_bytes * 4)
    first = parameter_count - tail_byte * 4
    if np.any(tail[first:first + (padded_count - parameter_count)] != 1):
        raise ValueError("Ternary tensor " + tensor_name + " has non-zero padding codes.")
    scale_start = int(scales_desc["offset"])
    scale_end = scale_start + int(scales_desc["nbytes"])
    position = scale_start
    while position < scale_end:
        size = min(_SCAN_CHUNK_BYTES, scale_end - position)
        handle.seek(position)
        values = np.frombuffer(handle.read(size), dtype=np.float16)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Ternary tensor " + tensor_name + " has non-finite or negative FP16 scales.")
        position += size


def verify_ternary_artifact(artifact_dir: str | Path) -> dict[str, Any]:
    """Validate the manifest and every byte range in a completed Forge Ternary artifact."""
    root = Path(artifact_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("The Forge Ternary output directory does not exist.")
    manifest_path = root / "forge_ternary.json"
    config_path = root / "config.json"
    readme_path = root / "README.txt"
    if not manifest_path.is_file() or not config_path.is_file() or not readme_path.is_file():
        raise ValueError("The Forge Ternary artifact is missing its manifest, config, or README.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("The Forge Ternary manifest or config is not valid JSON.") from exc
    if manifest.get("format") != FORMAT_NAME:
        raise ValueError("The output manifest does not identify the supported Forge Ternary format.")
    format_config = config.get("forge_ternary")
    if not isinstance(format_config, dict) or format_config.get("format") != FORMAT_NAME:
        raise ValueError("config.json does not point to this Forge Ternary format.")
    data_name = manifest.get("data_file")
    if not isinstance(data_name, str) or not data_name or Path(data_name).is_absolute() or ".." in Path(data_name).parts:
        raise ValueError("The Forge Ternary payload filename is invalid.")
    data_path = (root / data_name).resolve()
    if data_path == root or root not in data_path.parents or not data_path.is_file():
        raise ValueError("The Forge Ternary binary payload is missing or outside the artifact.")
    payload_bytes = data_path.stat().st_size
    tensor_map = manifest.get("tensor_map")
    if not isinstance(tensor_map, dict) or not tensor_map:
        raise ValueError("The Forge Ternary artifact contains no tensor map.")

    intervals: list[tuple[int, int, str]] = []
    ternary_parameters = 0
    ternary_matrices = 0
    storage_refs = 0

    def validate_storage(descriptor: Any, tensor_name: str, suffix: str) -> None:
        nonlocal storage_refs
        if not isinstance(descriptor, dict):
            raise ValueError("Tensor " + tensor_name + " is missing " + suffix + " storage metadata.")
        try:
            offset = int(descriptor["offset"])
            nbytes = int(descriptor["nbytes"])
            dtype = np.dtype(descriptor["dtype"])
            shape = descriptor["shape"]
            if not isinstance(shape, list) or any(not isinstance(dim, int) or dim < 0 for dim in shape):
                raise ValueError("invalid shape")
            count = math.prod(shape) if shape else 1
            expected = count * dtype.itemsize
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Tensor " + tensor_name + " has invalid " + suffix + " storage metadata.") from exc
        if dtype.hasobject or nbytes < 0 or nbytes != expected:
            raise ValueError("Tensor " + tensor_name + " has an inconsistent " + suffix + " byte count.")
        if offset < 0 or offset + nbytes > payload_bytes:
            raise ValueError("Tensor " + tensor_name + " points outside the Forge Ternary payload.")
        intervals.append((offset, offset + nbytes, tensor_name + ":" + suffix))
        storage_refs += 1

    for tensor_name, entry in tensor_map.items():
        if not isinstance(tensor_name, str) or not isinstance(entry, dict):
            raise ValueError("The Forge Ternary tensor map contains an invalid entry.")
        kind = entry.get("kind")
        if kind == "ternary":
            shape = entry.get("shape")
            if not isinstance(shape, list) or len(shape) != 2 or any(not isinstance(dim, int) or dim <= 0 for dim in shape):
                raise ValueError("Ternary tensor " + tensor_name + " has an invalid matrix shape.")
            parameter_count = math.prod(shape)
            group_size = entry.get("group_size")
            padding = entry.get("padding")
            if not isinstance(group_size, int) or group_size not in GROUP_SIZES or not isinstance(padding, int) or padding < 0:
                raise ValueError("Ternary tensor " + tensor_name + " has invalid group or padding metadata.")
            scale_exponent = entry.get("scale_exponent", 0)
            if isinstance(scale_exponent, bool) or not isinstance(scale_exponent, int) or abs(scale_exponent) > _MAX_SCALE_EXPONENT:
                raise ValueError("Ternary tensor " + tensor_name + " has an invalid scale exponent.")
            validate_storage(entry.get("codes_storage"), tensor_name, "codes")
            validate_storage(entry.get("scales_storage"), tensor_name, "scales")
            codes = entry["codes_storage"]
            scales = entry["scales_storage"]
            padded_count = parameter_count + padding
            if codes["dtype"] not in ("|u1", "uint8") or int(codes["nbytes"]) != (padded_count + 3) // 4:
                raise ValueError("Ternary tensor " + tensor_name + " has an invalid packed-code buffer.")
            if np.dtype(scales["dtype"]) != np.dtype(np.float16) or int(scales["nbytes"]) != ((padded_count + group_size - 1) // group_size) * 2:
                raise ValueError("Ternary tensor " + tensor_name + " has an invalid FP16 scale buffer.")
            with data_path.open("rb") as handle:
                _check_ternary_storage(handle, tensor_name, codes, scales, parameter_count, padded_count)
            ternary_parameters += parameter_count
            ternary_matrices += 1
        elif kind == "preserved":
            validate_storage(entry.get("storage"), tensor_name, "preserved")
        else:
            raise ValueError("Tensor " + tensor_name + " has an unsupported storage kind.")

    intervals.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, name in intervals:
        if start != cursor:
            raise ValueError("The Forge Ternary payload has an overlap or gap near " + name + ".")
        cursor = end
    if cursor != payload_bytes or storage_refs == 0:
        raise ValueError("The Forge Ternary payload is not fully referenced by the tensor map.")
    if ternary_matrices == 0 or ternary_parameters <= 0:
        raise ValueError("The Forge Ternary artifact contains no ternarized matrices.")
    if int(manifest.get("quantized_matrices", -1)) != ternary_matrices:
        raise ValueError("The Forge Ternary matrix count does not match its tensor map.")
    if int(manifest.get("quantized_parameters", -1)) != ternary_parameters:
        raise ValueError("The Forge Ternary parameter count does not match its tensor map.")
    total_bytes = _artifact_payload_bytes(root)
    if int(manifest.get("artifact_bytes", -1)) != total_bytes:
        raise ValueError("The Forge Ternary artifact byte count does not match the files on disk.")
    return {
        "valid": True,
        "artifact_bytes": total_bytes,
        "payload_bytes": payload_bytes,
        "quantized_parameters": ternary_parameters,
        "quantized_matrices": ternary_matrices,
        "tensors_checked": len(tensor_map),
        "storage_references_checked": storage_refs,
    }


def pack_ternary_codes(codes: np.ndarray) -> np.ndarray:
    """Pack four 2-bit codes per byte. 0=-1, 1=0, 2=+1; 3 is reserved."""
    values = np.asarray(codes)
    if values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values > 2):
        raise ValueError("Ternary codes must be unsigned or signed integers in the range 0..2.")
    values = values.astype(np.uint8, copy=False).reshape(-1)
    padding = (-values.size) % 4
    if padding:
        values = np.pad(values, (0, padding), constant_values=1)
    groups = values.reshape(-1, 4).astype(np.uint16)
    packed = groups[:, 0] | (groups[:, 1] << 2) | (groups[:, 2] << 4) | (groups[:, 3] << 6)
    return packed.astype(np.uint8)


def unpack_ternary_codes(packed: np.ndarray, count: int) -> np.ndarray:
    """Unpack exactly count codes and reject truncated buffers or reserved codes."""
    raw = np.asarray(packed, dtype=np.uint8).reshape(-1).astype(np.uint16)
    if not isinstance(count, (int, np.integer)) or count < 0 or count > raw.size * 4:
        raise ValueError("Requested ternary code count is outside the packed buffer.")
    shifts = np.array([0, 2, 4, 6], dtype=np.uint16)
    codes = ((raw[:, None] >> shifts[None, :]) & 3).reshape(-1)[:count].astype(np.uint8)
    if np.any(codes > 2):
        raise ValueError("Packed data contains the reserved ternary code 3.")
    return codes


def _validate_quantization_inputs(
    weight: np.ndarray,
    group_size: int,
    threshold_factor: float,
    threshold_mode: str,
) -> np.ndarray:
    array = np.asarray(weight)
    if array.ndim != 2 or array.dtype.kind != "f":
        raise ValueError("Ternary export accepts floating-point 2D weight matrices only.")
    if array.size == 0:
        raise ValueError("Ternary export cannot quantize an empty matrix.")
    if not np.isfinite(array).all():
        raise ValueError("Ternary export stopped: a weight matrix contains NaN or infinity.")
    if group_size not in GROUP_SIZES:
        raise ValueError("Group size must be 64, 128, or 256.")
    if not math.isfinite(threshold_factor) or not 0.25 <= threshold_factor <= 1.5:
        raise ValueError("Threshold factor must be between 0.25 and 1.5.")
    if threshold_mode not in THRESHOLD_MODES:
        raise ValueError("Threshold mode must be 'auto' or 'fixed'.")
    return array


def quantize_weight(
    weight: np.ndarray,
    group_size: int = 128,
    threshold_factor: float = 0.7,
    threshold_mode: str = "auto",
    return_stats: bool = False,
):
    """Ternarize in bounded group batches, optionally calibrating each group.

    Auto mode searches a deterministic threshold grid and chooses the lowest
    reconstruction-MSE candidate independently per group. Work memory is
    bounded by at most 8192 groups rather than the size of the whole matrix.
    The default three-value return remains compatible with v1 callers.
    """
    array = _validate_quantization_inputs(weight, group_size, threshold_factor, threshold_mode)
    flat = array.reshape(-1)
    group_count = (flat.size + group_size - 1) // group_size
    padded_count = group_count * group_size
    packed_output = np.empty(padded_count // 4, dtype=np.uint8)
    scales_output = np.empty(group_count, dtype=np.float16)
    padding = padded_count - flat.size

    original_sq_total = reconstructed_sq_total = dot_total = error_total = 0.0
    active_total = 0
    threshold_weighted = 0.0
    threshold_min = float("inf")
    threshold_max = 0.0
    batch_groups = 8192

    for group_start in range(0, group_count, batch_groups):
        group_end = min(group_start + batch_groups, group_count)
        current_groups = group_end - group_start
        value_start = group_start * group_size
        value_end = min(group_end * group_size, flat.size)
        valid_values = value_end - value_start

        groups = np.zeros((current_groups, group_size), dtype=np.float32)
        groups.reshape(-1)[:valid_values] = flat[value_start:value_end].astype(np.float32, copy=False)
        absolute = np.abs(groups)
        valid_counts = np.full(current_groups, group_size, dtype=np.float32)
        if group_end == group_count and padding:
            valid_counts[-1] = group_size - padding
        means = absolute.sum(axis=1) / valid_counts
        factors = np.full(current_groups, float(threshold_factor), dtype=np.float64)

        if threshold_mode == "auto":
            # Every distinct nonzero magnitude defines a possible active-set
            # boundary. Testing midpoints between adjacent sorted magnitudes
            # finds the exact best threshold for this group (within the allowed
            # factor range), rather than approximating it with a fixed grid.
            ordered = np.sort(absolute, axis=1)[:, ::-1]
            following = np.concatenate(
                (ordered[:, 1:], np.zeros((current_groups, 1), dtype=np.float32)), axis=1
            )
            boundaries = (ordered > following) & (ordered > 0)
            midpoint = (ordered.astype(np.float64) + following.astype(np.float64)) * 0.5
            safe_means = np.where(means > 0, means, 1.0).astype(np.float64)
            candidate_factors = midpoint / safe_means[:, None]
            valid = boundaries & (candidate_factors >= 0.25) & (candidate_factors <= 1.5)

            cumulative = np.cumsum(ordered, axis=1, dtype=np.float64)
            counts = np.arange(1, group_size + 1, dtype=np.float64)[None, :]
            # Clamp before the FP16 cast: overflow to inf would turn scores into NaN.
            candidate_scales = np.clip(cumulative / counts, -_FP16_MAX, _FP16_MAX).astype(np.float16).astype(np.float64)
            # Score using the scale after FP16 rounding, matching the values
            # that will actually be written to the artifact.
            scores = 2.0 * cumulative * candidate_scales - counts * np.square(candidate_scales)
            scores[~valid] = -np.inf
            best_indices = np.argmax(scores, axis=1)
            has_candidate = valid.any(axis=1)
            rows = np.arange(current_groups)
            factors[has_candidate] = candidate_factors[rows[has_candidate], best_indices[has_candidate]].astype(np.float32)
            del ordered, following, boundaries, midpoint, candidate_factors, safe_means
            del valid, cumulative, counts, candidate_scales, scores, best_indices, rows

        active = (absolute >= factors[:, None] * means[:, None]) & (absolute > 0)
        active_counts = active.sum(axis=1).astype(np.float32)
        active_sums = np.where(active, absolute, 0.0).sum(axis=1, dtype=np.float32)
        scales32 = np.divide(active_sums, active_counts, out=np.zeros_like(active_sums), where=active_counts > 0)
        scales16 = scales32.astype(np.float16)
        if not np.isfinite(scales16).all():
            raise ValueError("Ternary group scales exceed FP16 range; export stopped rather than corrupting weights.")
        if np.any((scales32 > 0) & (scales16 == 0)):
            raise ValueError("Some ternary group scales underflow in FP16; use a higher-precision scale format.")

        codes = np.ones(groups.shape, dtype=np.uint8)
        codes[active & (groups < 0)] = 0
        codes[active & (groups > 0)] = 2
        packed = pack_ternary_codes(codes.reshape(-1))
        output_start = group_start * group_size // 4
        packed_output[output_start:output_start + packed.size] = packed
        scales_output[group_start:group_end] = scales16

        if return_stats:
            original_sq = np.square(groups).sum(axis=1, dtype=np.float64)
            stored_scales = scales16.astype(np.float64)
            dot = active_sums.astype(np.float64) * stored_scales
            reconstructed_sq = active_counts.astype(np.float64) * np.square(stored_scales)
            squared_error = np.maximum(0.0, original_sq - (2.0 * dot) + reconstructed_sq)
            original_sq_total += float(original_sq.sum())
            reconstructed_sq_total += float(reconstructed_sq.sum())
            dot_total += float(dot.sum())
            error_total += float(squared_error.sum())
            active_total += int(active_counts.sum())
            threshold_weighted += float(np.sum(factors * valid_counts))
            threshold_min = min(threshold_min, float(factors.min()))
            threshold_max = max(threshold_max, float(factors.max()))

        del groups, absolute, active, codes, packed, scales32, scales16

    if not return_stats:
        return packed_output, scales_output, padding

    original_norm = math.sqrt(max(0.0, original_sq_total))
    reconstructed_norm = math.sqrt(max(0.0, reconstructed_sq_total))
    cosine = dot_total / (original_norm * reconstructed_norm) if original_norm and reconstructed_norm else 1.0
    mse = error_total / flat.size
    stats = {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "relative_rmse": math.sqrt(mse / max(original_sq_total / flat.size, 1e-30)),
        "cosine_similarity": float(max(-1.0, min(1.0, cosine))),
        "zero_fraction": float(1.0 - active_total / flat.size),
        "active_fraction": float(active_total / flat.size),
        "threshold_factor_mean": float(threshold_weighted / flat.size),
        "threshold_factor_min": float(threshold_min),
        "threshold_factor_max": float(threshold_max),
        "original_l2": original_norm,
        "reconstructed_l2": reconstructed_norm,
        "dot_product": dot_total,
    }
    return packed_output, scales_output, padding, stats

def _scale_exponent(array: np.ndarray) -> int:
    """Power-of-two exponent that brings the mean nonzero magnitude close to 1.

    Ternarization is scale-invariant, so normalizing by this power of two changes
    no codes; it only keeps the FP16 group scales inside their representable range.
    """
    flat = np.asarray(array).reshape(-1)
    chunk_size = 1 << 22
    total = 0.0
    count = 0
    for start in range(0, flat.size, chunk_size):
        magnitudes = np.abs(flat[start:start + chunk_size].astype(np.float64))
        nonzero = magnitudes[magnitudes > 0]
        total += float(nonzero.sum())
        count += int(nonzero.size)
    if count == 0 or not math.isfinite(total):
        return 0
    exponent = math.floor(math.log2(total / count))
    return int(max(-_MAX_SCALE_EXPONENT, min(_MAX_SCALE_EXPONENT, exponent)))


def _restore_stat_units(stats: dict[str, float], scale_exponent: int) -> dict[str, float]:
    """Express reconstruction stats measured on normalized weights in original units."""
    unit = 2.0 ** scale_exponent
    restored = dict(stats)
    restored["mse"] = stats["mse"] * unit * unit
    restored["rmse"] = stats["rmse"] * unit
    restored["original_l2"] = stats["original_l2"] * unit
    restored["reconstructed_l2"] = stats["reconstructed_l2"] * unit
    restored["dot_product"] = stats["dot_product"] * unit * unit
    return restored


def dequantize_weight(
    packed: np.ndarray,
    scales: np.ndarray,
    shape: tuple[int, int],
    group_size: int = 128,
    scale_exponent: int = 0,
) -> np.ndarray:
    """Reference decoder for tests and future Forge runtime integrations."""
    if group_size not in GROUP_SIZES or len(shape) != 2 or any(int(dim) < 1 for dim in shape):
        raise ValueError("Invalid ternary matrix shape or group size.")
    if isinstance(scale_exponent, bool) or not isinstance(scale_exponent, (int, np.integer)) or abs(int(scale_exponent)) > _MAX_SCALE_EXPONENT:
        raise ValueError("Invalid ternary scale exponent.")
    count = int(shape[0]) * int(shape[1])
    padded_count = ((count + group_size - 1) // group_size) * group_size
    codes = unpack_ternary_codes(packed, padded_count)
    scale_values = np.asarray(scales, dtype=np.float32).reshape(-1)
    expected_scales = padded_count // group_size
    if scale_values.size != expected_scales or not np.isfinite(scale_values).all():
        raise ValueError("Ternary scale count or values do not match the packed matrix.")
    if scale_exponent:
        scale_values = np.ldexp(scale_values, int(scale_exponent)).astype(np.float32)
    levels = np.where(codes == 0, -1.0, np.where(codes == 2, 1.0, 0.0)).astype(np.float32)
    repeated_scales = np.repeat(scale_values, group_size)
    return (levels * repeated_scales)[:count].reshape(shape)


def _quantizable_name(
    key: str,
    preserve_embeddings: bool = True,
    preserve_vision: bool = True,
) -> bool:
    lower = key.lower()
    if any(token in lower for token in PROTECTED_ALWAYS):
        return False
    if not lower.endswith("weight"):
        return False
    modules = lower[:-len("weight")].rstrip(".").split(".")
    if preserve_embeddings and any(
        module in PROTECTED_EMBEDDING_MODULES or module.endswith("_embeddings")
        for module in modules
    ):
        return False
    if preserve_embeddings and modules and modules[-1] in PROTECTED_OUTPUT_HEAD_MODULES:
        return False
    if preserve_vision and any(token in lower for token in ("vision", "visual", "image", "projector", "connector")):
        return False
    return True


def _is_float_dtype(dtype: Any) -> bool:
    """Recognize NumPy floating types and BF16 dtypes exposed by ml_dtypes."""
    return getattr(dtype, "kind", None) == "f" or "bfloat16" in str(dtype).lower()


def should_quantize_weight(
    key: str,
    array: Any,
    preserve_embeddings: bool = True,
    preserve_vision: bool = True,
) -> bool:
    """Select floating-point 2D weight matrices; keep norms, biases and protected layers."""
    shape = getattr(array, "shape", ())
    dtype = getattr(array, "dtype", "")
    return len(shape) == 2 and _quantizable_name(key, preserve_embeddings, preserve_vision) and _is_float_dtype(dtype)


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


def _append_array(sink, value: np.ndarray) -> dict[str, Any]:
    """Append one contiguous tensor to the v2 binary payload and return its descriptor."""
    array = np.ascontiguousarray(value)
    if array.dtype.byteorder == ">":
        array = array.byteswap().view(array.dtype.newbyteorder("<"))
    offset = sink.tell()
    # Write through a uint8 view: buffer export fails for ml_dtypes BF16 arrays.
    sink.write(array.reshape(-1).view(np.uint8))
    return {"offset": offset, "nbytes": int(array.nbytes), "dtype": array.dtype.str,
            "shape": [int(dim) for dim in array.shape]}


def _aggregate_quality(accumulator: dict[str, float], stats: dict[str, float], count: int) -> None:
    accumulator["squared_error"] += float(stats["mse"]) * count
    accumulator["original_sq"] += float(stats["original_l2"]) ** 2
    accumulator["reconstructed_sq"] += float(stats["reconstructed_l2"]) ** 2
    accumulator["dot"] += float(stats["dot_product"])
    accumulator["zero_count"] += float(stats["zero_fraction"]) * count
    accumulator["threshold_sum"] += float(stats["threshold_factor_mean"]) * count
    accumulator["threshold_min"] = min(accumulator["threshold_min"], float(stats["threshold_factor_min"]))
    accumulator["threshold_max"] = max(accumulator["threshold_max"], float(stats["threshold_factor_max"]))


def quantize_model_directory(
    source_dir: str | Path,
    output_dir: str | Path,
    group_size: int = 128,
    threshold_factor: float = 0.7,
    preserve_embeddings: bool = True,
    preserve_vision: bool = True,
    threshold_mode: str = "auto",
    log=print,
) -> dict[str, Any]:
    """Convert a fused MLX directory into a memory-bounded Forge Ternary v2 artifact.

    Source safetensors are read one tensor at a time. Output arrays are appended
    immediately to one binary payload, avoiding a second in-memory shard. For
    already-quantized MLX source weights, Forge dequantizes one eligible matrix
    at a time, then writes its ternary representation and preserves quantization
    metadata for any packed tensors which remain unmodified.
    """
    try:
        import mlx.core as mx
        from safetensors import safe_open
    except Exception as exc:
        raise RuntimeError("Forge Ternary export requires MLX and safetensors in Forge's Python environment.") from exc

    if group_size not in GROUP_SIZES:
        raise ValueError("Group size must be 64, 128, or 256.")
    if not math.isfinite(threshold_factor) or not 0.25 <= threshold_factor <= 1.5:
        raise ValueError("Threshold factor must be between 0.25 and 1.5.")
    if threshold_mode not in THRESHOLD_MODES:
        raise ValueError("Threshold mode must be 'auto' or 'fixed'.")

    source = Path(source_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not source.is_dir():
        raise ValueError("The fused model directory does not exist.")
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Source and output directories must be separate and cannot contain one another.")
    config_path = source / "config.json"
    if not config_path.is_file():
        raise ValueError("The fused model is missing config.json.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    quant_config = config.get("quantization") or config.get("quantization_config") or {}
    if not isinstance(quant_config, dict):
        raise ValueError("The source model has an unsupported quantization configuration.")
    q_group = int(quant_config["group_size"]) if quant_config.get("group_size") is not None else None
    q_bits = int(quant_config["bits"]) if quant_config.get("bits") is not None else None
    q_mode = str(quant_config.get("mode", "affine")) if quant_config else "affine"

    shards = sorted(source.rglob("*.safetensors"))
    if not shards:
        raise ValueError("No safetensors weight files were found in the fused model.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("The ternary output directory already exists and is not empty.")

    stage = Path(tempfile.mkdtemp(prefix=destination.name + ".ternary-tmp-", dir=destination.parent))
    data_path = stage / DATA_FILE
    tensor_map: dict[str, dict[str, Any]] = {}
    total_parameters = quantized_parameters = 0
    original_weight_bytes = quantized_source_bytes = quantized_storage_bytes = 0
    output_weight_bytes = 0
    quality = {
        "squared_error": 0.0, "original_sq": 0.0, "reconstructed_sq": 0.0,
        "dot": 0.0, "zero_count": 0.0, "threshold_sum": 0.0,
        "threshold_min": float("inf"), "threshold_max": 0.0,
    }
    quantized_matrices = 0
    output_shards: list[str] = []
    reader_stack = ExitStack()

    try:
        # Index every shard first: MLX can split a packed weight and its scales/biases
        # across shards, and a per-shard view would miss those companions.
        readers: dict[Path, Any] = {}
        key_index: dict[str, Path] = {}
        for shard in shards:
            reader = reader_stack.enter_context(safe_open(str(shard), framework="np"))
            readers[shard] = reader
            for key in reader.keys():
                if key in key_index:
                    raise ValueError("Tensor " + key + " appears in more than one safetensors shard.")
                key_index[key] = shard
        key_set = key_index

        def fetch(name: str) -> np.ndarray:
            return np.asarray(readers[key_index[name]].get_tensor(name))

        skipped_side_keys: set[str] = set()
        if quant_config:
            for candidate in key_index:
                if candidate.endswith(".weight") and candidate[:-len(".weight")] + ".scales" in key_index:
                    if _quantizable_name(candidate, preserve_embeddings, preserve_vision):
                        prefix = candidate[:-len(".weight")]
                        skipped_side_keys.add(prefix + ".scales")
                        skipped_side_keys.add(prefix + ".biases")
        _copy_non_weight_files(source, stage)
        output_config = dict(config)
        output_config.pop("quantization", None)
        output_config.pop("quantization_config", None)
        output_config["forge_ternary"] = {
            "format": FORMAT_NAME, "manifest": "forge_ternary.json",
            "data_file": DATA_FILE, "source_quantization": quant_config or None,
        }
        (stage / "config.json").write_text(json.dumps(output_config, indent=2), encoding="utf-8")

        with data_path.open("wb") as sink:
            for shard_index, shard in enumerate(shards, 1):
                original_weight_bytes += shard.stat().st_size
                relative = shard.relative_to(source)
                log("Ternary export: reading tensor shard " + str(shard_index) + "/" + str(len(shards)) + " (" + relative.name + ").")
                with nullcontext(readers[shard]) as reader:
                    keys = list(reader.keys())

                    for key in keys:
                        if key in skipped_side_keys:
                            continue
                        value = np.asarray(reader.get_tensor(key))
                        source_dtype = str(value.dtype)
                        source_nbytes = int(value.nbytes)
                        shape = tuple(int(dim) for dim in value.shape)
                        is_matrix = key.endswith(".weight") and len(shape) == 2
                        prefix = key[:-len(".weight")] if is_matrix else ""
                        scales_key = prefix + ".scales" if is_matrix else ""
                        biases_key = prefix + ".biases" if is_matrix else ""
                        is_source_quantized = bool(is_matrix and scales_key in key_set)
                        logical_shape = shape
                        should = bool(is_matrix and _quantizable_name(key, preserve_embeddings, preserve_vision))

                        if is_source_quantized:
                            if q_group is None or q_bits is None:
                                raise ValueError("Packed MLX weights were found but config.json is missing group_size or bits.")
                            if q_group < 1 or q_bits not in (2, 4, 8):
                                raise ValueError("The source model has unsupported MLX quantization parameters.")
                            if q_mode not in {"affine", "mxfp4", "mxfp8", "nvfp4"}:
                                raise ValueError("Unsupported source MLX quantization mode: " + q_mode)
                            logical_shape = (shape[0], shape[-1] * 32 // q_bits)
                            if should:
                                source_scales = fetch(scales_key)
                                source_biases = fetch(biases_key) if biases_key in key_set else None
                                dense = mx.dequantize(
                                    mx.array(value), mx.array(source_scales),
                                    mx.array(source_biases) if source_biases is not None else None,
                                    group_size=q_group, bits=q_bits, mode=q_mode,
                                )
                                value = np.asarray(dense.astype(mx.float32))
                                del dense, source_scales
                                if source_biases is not None:
                                    del source_biases

                        if should and (is_source_quantized or _is_float_dtype(value.dtype)):
                            # BF16 is represented as a non-native NumPy kind by
                            # some safetensors builds; cast it explicitly before
                            # the calibration math, which is performed in FP32.
                            quant_input = value if is_source_quantized else value.astype(np.float32, copy=False)
                            # Normalize by a power of two so FP16 group scales stay in range for
                            # matrices with very small or very large magnitudes. The exponent is
                            # stored per tensor and restored when the weights are decoded.
                            scale_exponent = _scale_exponent(quant_input)
                            normalized = np.ldexp(np.asarray(quant_input, dtype=np.float32), -scale_exponent).astype(np.float32, copy=False)
                            packed, scales_out, padding, stats = quantize_weight(
                                normalized, group_size=group_size, threshold_factor=threshold_factor,
                                threshold_mode=threshold_mode, return_stats=True,
                            )
                            stats = _restore_stat_units(stats, scale_exponent)
                            del normalized
                            codes_key = key + ".__forge_ternary_codes"
                            scales_out_key = key + ".__forge_ternary_scales"
                            codes_storage = _append_array(sink, packed)
                            scales_storage = _append_array(sink, scales_out)
                            tensor_map[key] = {
                                "kind": "ternary", "codes_key": codes_key, "scales_key": scales_out_key,
                                "codes_storage": codes_storage, "scales_storage": scales_storage,
                                "shape": list(logical_shape), "source_dtype": source_dtype,
                                "source_quantization": {"bits": q_bits, "group_size": q_group, "mode": q_mode} if is_source_quantized else None,
                                "group_size": group_size, "padding": padding, "scale_exponent": scale_exponent,
                                "threshold_mode": threshold_mode, "quality": stats, "source_shard": str(relative),
                            }
                            count = int(np.prod(logical_shape, dtype=np.int64))
                            quantized_parameters += count
                            total_parameters += count
                            quantized_matrices += 1
                            quantized_source_bytes += source_nbytes
                            if is_source_quantized:
                                quantized_source_bytes += int(fetch(scales_key).nbytes)
                                if biases_key in key_set:
                                    quantized_source_bytes += int(fetch(biases_key).nbytes)
                            quantized_storage_bytes += int(packed.nbytes + scales_out.nbytes)
                            output_weight_bytes += int(packed.nbytes + scales_out.nbytes)
                            _aggregate_quality(quality, stats, count)
                            del packed, scales_out, quant_input, value
                        else:
                            storage = _append_array(sink, value)
                            tensor_map[key] = {
                                "kind": "preserved", "storage": storage, "shape": list(logical_shape),
                                "stored_shape": list(shape), "dtype": source_dtype,
                                "source_quantization": {"bits": q_bits, "group_size": q_group, "mode": q_mode} if is_source_quantized else None,
                                "source_shard": str(relative),
                            }
                            if not key.endswith((".scales", ".biases")):
                                total_parameters += int(np.prod(logical_shape, dtype=np.int64)) if logical_shape else 1
                            output_weight_bytes += int(value.nbytes)
                            del value
                output_shards.append(str(relative))

            sink.flush()
            os.fsync(sink.fileno())

        if quantized_parameters == 0:
            raise ValueError("No eligible floating-point or supported MLX-quantized matrix weights were found to ternarize.")

        payload_bytes = data_path.stat().st_size
        original_norm = math.sqrt(max(0.0, quality["original_sq"]))
        reconstructed_norm = math.sqrt(max(0.0, quality["reconstructed_sq"]))
        cosine = quality["dot"] / (original_norm * reconstructed_norm) if original_norm and reconstructed_norm else 1.0
        result = {
            "format": FORMAT_NAME,
            "compatibility": "Forge custom packed format; not directly loadable by standard MLX-LM or Transformers",
            "data_file": DATA_FILE,
            "storage": "one sequential binary tensor payload with byte offsets in tensor_map",
            "quantization": "symmetric ternary {-1, 0, +1}",
            "packing": "four 2-bit codes per byte; code 3 reserved",
            "threshold_mode": threshold_mode,
            "threshold_factor": threshold_factor if threshold_mode == "fixed" else None,
            "selected_threshold_factor_mean": round(quality["threshold_sum"] / max(1, quantized_parameters), 6),
            "selected_threshold_factor_min": round(quality["threshold_min"], 6),
            "selected_threshold_factor_max": round(quality["threshold_max"], 6),
            "group_size": group_size,
            "scale_dtype": "float16",
            "preserve_embeddings_and_output_head": preserve_embeddings,
            "preserve_vision": preserve_vision,
            "always_preserve": ["normalization weights", "biases", "non-matrix tensors"],
            "source_quantization": quant_config or None,
            "total_parameters": total_parameters,
            "quantized_parameters": quantized_parameters,
            "quantized_matrices": quantized_matrices,
            "quantized_fraction": round(quantized_parameters / max(1, total_parameters), 6),
            "effective_bits_per_quantized_weight": round(8 * quantized_storage_bytes / max(1, quantized_parameters), 4),
            "quantized_source_bytes": quantized_source_bytes,
            "quantized_storage_bytes": quantized_storage_bytes,
            "original_weight_bytes": original_weight_bytes,
            "output_weight_bytes": output_weight_bytes,
            "payload_bytes": payload_bytes,
            "weight_file_savings_percent": round(100 * (1 - output_weight_bytes / max(1, original_weight_bytes)), 2),
            "quality": {
                "mse": quality["squared_error"] / max(1, quantized_parameters),
                "rmse": math.sqrt(quality["squared_error"] / max(1, quantized_parameters)),
                "relative_rmse": math.sqrt(quality["squared_error"] / max(1, quality["original_sq"])),
                "cosine_similarity": float(max(-1.0, min(1.0, cosine))),
                "zero_fraction": quality["zero_count"] / max(1, quantized_parameters),
                "active_fraction": 1.0 - quality["zero_count"] / max(1, quantized_parameters),
            },
            "model_files": output_shards,
            "tensor_map": tensor_map,
        }
        manifest = stage / "forge_ternary.json"
        manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")
        (stage / "README.txt").write_text(
            "Forge Ternary experimental checkpoint (v2)\n\n"
            "Eligible matrices are stored as packed 2-bit ternary codes and per-group FP16 scales. "
            "Preserved tensors are stored losslessly in weights.forgebin. forge_ternary.json maps "
            "tensor names to byte offsets, dtypes, and shapes. The artifact is Forge-specific and "
            "is not directly loadable by stock MLX-LM or Transformers; its native inference loader "
            "is not included. This export uses post-training quantization, not ternary-aware CPT/QAT. "
            "Keep the original checkpoint and compare quality before relying on the artifact.\n",
            encoding="utf-8",
        )
        # Stabilize the self-reported size after the manifest contains its own byte count.
        result["artifact_bytes"] = 0
        for _ in range(5):
            manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")
            actual_bytes = _artifact_payload_bytes(stage)
            if actual_bytes == result["artifact_bytes"]:
                break
            result["artifact_bytes"] = actual_bytes
        else:
            raise ValueError("Could not stabilize the Forge Ternary artifact size metadata.")
        manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")
        actual_bytes = _artifact_payload_bytes(stage)
        if actual_bytes != result["artifact_bytes"]:
            raise ValueError("The Forge Ternary artifact size changed after finalizing its manifest.")
        if destination.exists():
            destination.rmdir()
        os.replace(stage, destination)
        log(
            "Ternary export complete: " + str(quantized_parameters) + " / " + str(total_parameters)
            + " parameters quantized; " + str(quantized_matrices) + " matrices; "
            + str(round(result["artifact_bytes"] / (1024 ** 3), 2)) + " GiB; "
            + "relative RMSE " + str(round(result["quality"]["relative_rmse"], 5)) + "."
        )
        return result
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    finally:
        reader_stack.close()

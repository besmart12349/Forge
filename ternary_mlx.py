"""Ternary-valued checkpoints in the standard, stock-MLX-compatible format."""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ternary_quant import dequantize_weight, quantize_weight, should_quantize_weight

FORMAT_NAME = "forge-ternary-mlx-v1"
DEFAULT_SHARD_BYTES = 512 * 1024 * 1024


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


def _load_mlx_core():
    try:
        import mlx.core as mx
    except Exception as exc:
        raise RuntimeError("Ternary MLX export requires Apple's MLX runtime on Apple silicon.") from exc
    return mx


def verify_ternary_mlx_directory(model_dir: str | Path) -> dict[str, Any]:
    """Verify indexed MLX Safetensors shards and ternary groups using native MLX I/O."""
    root = Path(model_dir).expanduser().resolve()
    config_path = root / "config.json"
    index_path = root / "model.safetensors.index.json"
    report_path = root / "forge_ternary_mlx.json"
    if not root.is_dir() or not config_path.is_file() or not index_path.is_file() or not report_path.is_file():
        raise ValueError("Ternary MLX export is missing config.json, its Safetensors index, or its report.")

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        index = json.loads(index_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Ternary MLX metadata is unreadable.") from exc

    if config.get("quantization") or config.get("quantization_config"):
        raise ValueError("Ternary MLX config still declares packed MLX quantization.")
    if report.get("format") != FORMAT_NAME or report.get("compatibility") != "stock-mlx-lm":
        raise ValueError("The output report does not identify a stock-MLX-compatible ternary export.")

    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("The MLX Safetensors index has no weight map.")
    shard_values = list(weight_map.values())
    if any(not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors") for name in shard_values):
        raise ValueError("The MLX index contains an invalid shard filename.")
    files = sorted(set(shard_values))
    for filename in files:
        if not (root / filename).is_file():
            raise ValueError("The MLX index references a missing shard: " + filename)

    quantized_tensors = report.get("quantized_tensors")
    group_size = report.get("group_size")
    if (
        not isinstance(quantized_tensors, list)
        or not quantized_tensors
        or any(not isinstance(name, str) for name in quantized_tensors)
        or len(set(quantized_tensors)) != len(quantized_tensors)
        or not isinstance(group_size, int)
        or group_size < 1
    ):
        raise ValueError("The export report is missing a valid ternary tensor list or group size.")

    quantized_by_shard: dict[str, list[str]] = {filename: [] for filename in files}
    for tensor_name in quantized_tensors:
        filename = weight_map.get(tensor_name)
        if filename not in quantized_by_shard:
            raise ValueError("The report references a missing ternary tensor: " + tensor_name)
        quantized_by_shard[filename].append(tensor_name)

    mx = _load_mlx_core()
    seen: set[str] = set()
    for filename in files:
        shard_weights = mx.load(str(root / filename))
        if not isinstance(shard_weights, dict):
            raise ValueError("MLX did not load a tensor dictionary from shard: " + filename)
        shard_keys = set(shard_weights)
        expected_keys = {key for key, shard in weight_map.items() if shard == filename}
        if shard_keys != expected_keys:
            raise ValueError("The MLX shard contents do not match the index: " + filename)
        seen.update(shard_keys)

        for tensor_name in quantized_by_shard[filename]:
            values = np.asarray(shard_weights[tensor_name].astype(mx.float32)).reshape(-1)
            if not np.isfinite(values).all():
                raise ValueError("A saved ternary tensor contains NaN or infinity: " + tensor_name)
            for start in range(0, values.size, group_size):
                group = values[start:start + group_size]
                nonzero = group[np.nonzero(group)]
                if nonzero.size and not np.allclose(
                    np.abs(nonzero), abs(float(nonzero[0])), rtol=1e-2, atol=1e-7
                ):
                    raise ValueError("A saved tensor is not ternary within group: " + tensor_name)

    if seen != set(weight_map):
        raise ValueError("The MLX weight index contains missing or duplicate tensor entries.")

    quantized_parameters = int(report.get("quantized_parameters", 0))
    quantized_matrices = int(report.get("quantized_matrices", 0))
    if quantized_parameters <= 0 or quantized_matrices != len(quantized_tensors):
        raise ValueError("The export report's ternary tensor counts are inconsistent.")

    return {
        "valid": True,
        "compatibility": "stock-mlx-lm",
        "tensors_checked": len(weight_map),
        "quantized_matrices": quantized_matrices,
        "quantized_parameters": quantized_parameters,
        "shards_checked": len(files),
    }


def export_ternary_mlx_directory(
    source_dir: str | Path,
    output_dir: str | Path,
    group_size: int = 128,
    threshold_factor: float = 0.7,
    threshold_mode: str = "auto",
    preserve_embeddings: bool = True,
    preserve_vision: bool = True,
    shard_bytes: int = DEFAULT_SHARD_BYTES,
    log=print,
) -> dict[str, Any]:
    """Ternarize dense MLX matrices and write ordinary MLX Safetensors shards."""
    source = Path(source_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not source.is_dir():
        raise ValueError("The dequantized MLX source directory does not exist.")
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Source and output directories must be separate and cannot contain one another.")
    if group_size not in (64, 128, 256):
        raise ValueError("Group size must be 64, 128, or 256.")
    if not math.isfinite(threshold_factor) or not 0.25 <= threshold_factor <= 1.5:
        raise ValueError("Threshold factor must be between 0.25 and 1.5.")
    if threshold_mode not in ("auto", "fixed"):
        raise ValueError("Threshold mode must be auto or fixed.")
    if not isinstance(shard_bytes, int) or shard_bytes < 16 * 1024 * 1024:
        raise ValueError("Output shard size must be at least 16 MiB.")

    config_path = source / "config.json"
    if not config_path.is_file():
        raise ValueError("The MLX source directory is missing config.json.")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("The MLX source config.json is unreadable.") from exc
    if not isinstance(config, dict):
        raise ValueError("The MLX source config.json must contain an object.")
    if config.get("quantization") or config.get("quantization_config"):
        raise ValueError("The source MLX model is still quantized. Dequantize it before ternary export.")

    shards = sorted(source.rglob("*.safetensors"))
    if not shards:
        raise ValueError("No MLX Safetensors weight files were found.")

    mx = _load_mlx_core()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError("The Ternary MLX destination already exists and is not empty.")
    stage = Path(tempfile.mkdtemp(prefix=destination.name + ".ternary-mlx-tmp-", dir=destination.parent))
    temp_shards: list[Path] = []
    temp_shard_keys: list[list[str]] = []
    weight_map: dict[str, str] = {}
    buffer: dict[str, Any] = {}
    buffer_bytes = 0
    total_parameters = 0
    quantized_parameters = 0
    quantized_matrices = 0
    original_weight_bytes = 0
    output_weight_bytes = 0
    quality = {"squared_error": 0.0, "original_sq": 0.0, "reconstructed_sq": 0.0, "dot": 0.0}
    quantized_tensors: list[str] = []

    def flush_shard() -> None:
        nonlocal buffer, buffer_bytes
        if not buffer:
            return
        shard_path = stage / ("forge-weights-" + str(len(temp_shards) + 1).zfill(5) + ".safetensors")
        mx.save_safetensors(str(shard_path), buffer, metadata={"format": "mlx"})
        temp_shards.append(shard_path)
        temp_shard_keys.append(list(buffer))
        buffer = {}
        buffer_bytes = 0

    try:
        _copy_non_weight_files(source, stage)
        for shard_index, shard in enumerate(shards, 1):
            log("Ternary MLX: reading source shard " + str(shard_index) + "/" + str(len(shards)) + " (" + shard.name + ").")
            source_weights = mx.load(str(shard))
            if not isinstance(source_weights, dict) or not source_weights:
                raise ValueError("MLX could not load the source Safetensors shard: " + shard.name)
            keys = list(source_weights)
            key_set = set(keys)
            for key in keys:
                if key.endswith(".scales") and key[:-len(".scales")] + ".weight" in key_set:
                    raise ValueError("Packed MLX tensors remain in the source. Re-export with MLX dequantization enabled.")

            for key in keys:
                value = source_weights.pop(key)
                tensor_shape = tuple(int(dim) for dim in value.shape)
                original_weight_bytes += int(value.nbytes)

                if should_quantize_weight(key, value, preserve_embeddings, preserve_vision):
                    quant_input = np.asarray(value.astype(mx.float32))
                    packed, scales, _padding, stats = quantize_weight(
                        quant_input,
                        group_size=group_size,
                        threshold_factor=threshold_factor,
                        threshold_mode=threshold_mode,
                        return_stats=True,
                    )
                    decoded = dequantize_weight(packed, scales, tensor_shape, group_size)
                    ternary_value = mx.array(decoded).astype(value.dtype)

                    quantized_tensors.append(key)
                    quantized_parameters += int(value.size)
                    quantized_matrices += 1
                    quality["squared_error"] += float(stats["mse"]) * int(value.size)
                    quality["original_sq"] += float(stats["original_l2"]) ** 2
                    quality["reconstructed_sq"] += float(stats["reconstructed_l2"]) ** 2
                    quality["dot"] += float(stats["dot_product"])
                    del quant_input, packed, scales, decoded
                else:
                    ternary_value = value

                tensor_bytes = int(ternary_value.nbytes)
                if buffer and buffer_bytes + tensor_bytes > shard_bytes:
                    flush_shard()
                buffer[key] = ternary_value
                buffer_bytes += tensor_bytes
                total_parameters += int(value.size)
                output_weight_bytes += tensor_bytes
                del value, ternary_value

            del source_weights
            log("Ternary MLX: processed " + str(shard_index) + "/" + str(len(shards)) + " source shards.")

        flush_shard()
        if quantized_parameters == 0:
            raise ValueError("No eligible dense floating-point matrices were found to ternarize.")

        shard_count = len(temp_shards)
        final_names = []
        for index, temp_path in enumerate(temp_shards, 1):
            final_name = (
                "model.safetensors" if shard_count == 1
                else "model-" + str(index).zfill(5) + "-of-" + str(shard_count).zfill(5) + ".safetensors"
            )
            temp_path.rename(stage / final_name)
            final_names.append(final_name)

        for final_name, tensor_names in zip(final_names, temp_shard_keys):
            for key in tensor_names:
                weight_map[key] = final_name

        output_config = dict(config)
        output_config.pop("quantization", None)
        output_config.pop("quantization_config", None)
        output_config.pop("forge_ternary", None)
        (stage / "config.json").write_text(json.dumps(output_config, indent=2), encoding="utf-8")
        (stage / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": output_weight_bytes}, "weight_map": weight_map}, indent=2),
            encoding="utf-8",
        )

        original_norm = math.sqrt(max(0.0, quality["original_sq"]))
        reconstructed_norm = math.sqrt(max(0.0, quality["reconstructed_sq"]))
        cosine = quality["dot"] / (original_norm * reconstructed_norm) if original_norm and reconstructed_norm else 1.0
        report = {
            "format": FORMAT_NAME,
            "compatibility": "stock-mlx-lm",
            "storage": "ordinary MLX Safetensors shards; ternary values stored in the source MLX dtype",
            "packed_2bit_storage": False,
            "group_size": group_size,
            "threshold_mode": threshold_mode,
            "threshold_factor": threshold_factor if threshold_mode == "fixed" else None,
            "preserve_embeddings": preserve_embeddings,
            "preserve_vision": preserve_vision,
            "total_parameters": total_parameters,
            "quantized_parameters": quantized_parameters,
            "quantized_matrices": quantized_matrices,
            "quantized_fraction": round(quantized_parameters / max(1, total_parameters), 6),
            "original_weight_bytes": original_weight_bytes,
            "output_weight_bytes": output_weight_bytes,
            "storage_savings_percent": round(100 * (1 - output_weight_bytes / max(1, original_weight_bytes)), 2),
            "quality": {
                "mse": quality["squared_error"] / max(1, quantized_parameters),
                "relative_rmse": math.sqrt(quality["squared_error"] / max(1, quality["original_sq"])),
                "cosine_similarity": float(max(-1.0, min(1.0, cosine))),
            },
            "quantized_tensors": quantized_tensors,
        }
        (stage / "forge_ternary_mlx.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if destination.exists():
            destination.rmdir()
        os.replace(stage, destination)
        try:
            verification = verify_ternary_mlx_directory(destination)
        except Exception:
            shutil.rmtree(destination, ignore_errors=True)
            raise
        report["verification"] = verification
        (destination / "forge_ternary_mlx.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        log(
            "Ternary MLX export complete: " + str(quantized_parameters) + " / " + str(total_parameters)
            + " parameters ternarized; " + str(quantized_matrices) + " matrices; "
            + "relative RMSE " + str(round(report["quality"]["relative_rmse"], 5)) + "."
        )
        return report
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

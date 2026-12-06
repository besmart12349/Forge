"""Write ternary-valued weights as a standard, stock-MLX-compatible checkpoint.

The ternary values are reconstructed into the source floating-point dtype and
saved in ordinary safetensors shards. This is an interoperability export, not
a packed 2-bit format: storage size is therefore similar to the source dtype.
"""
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


def _is_bfloat16(dtype: Any) -> bool:
    return "bfloat16" in str(dtype).lower()


def verify_ternary_mlx_directory(model_dir: str | Path) -> dict[str, Any]:
    """Verify standard MLX shard/index structure and exact ternary group values."""
    root = Path(model_dir).expanduser().resolve()
    config_path = root / "config.json"
    index_path = root / "model.safetensors.index.json"
    report_path = root / "forge_ternary_mlx.json"
    if not root.is_dir() or not config_path.is_file() or not index_path.is_file() or not report_path.is_file():
        raise ValueError("Ternary MLX export is missing config.json, its safetensors index, or its report.")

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
        raise ValueError("The MLX safetensors index has no weight map.")

    try:
        # safetensors.numpy maps BF16 through ml_dtypes; register the dtype
        # before its NumPy backend is imported by a reader or writer.
        import importlib
        importlib.import_module("ml_dtypes")
        from safetensors import safe_open
    except Exception as exc:
        raise RuntimeError("Verifying a Ternary MLX export requires safetensors and ml-dtypes for BF16 support.") from exc

    shard_values = list(weight_map.values())
    if any(not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors") for name in shard_values):
        raise ValueError("The MLX index contains an invalid shard filename.")
    files = sorted(set(shard_values))

    seen: set[str] = set()
    for filename in files:
        path = root / filename
        if not path.is_file():
            raise ValueError("The MLX index references a missing shard: " + filename)
        with safe_open(str(path), framework="np") as reader:
            shard_keys = set(reader.keys())
            expected_keys = {key for key, shard in weight_map.items() if shard == filename}
            if shard_keys != expected_keys:
                raise ValueError("The MLX shard contents do not match the index: " + filename)
            seen.update(shard_keys)

    if seen != set(weight_map):
        raise ValueError("The MLX weight index contains missing or duplicate tensor entries.")

    quantized_tensors = report.get("quantized_tensors")
    group_size = report.get("group_size")
    if not isinstance(quantized_tensors, list) or not quantized_tensors or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("The export report is missing its ternary tensor list or group size.")

    # Check that every saved quantized group contains only {-scale, 0, +scale}.
    for tensor_name in quantized_tensors:
        filename = weight_map.get(tensor_name)
        if filename is None:
            raise ValueError("The report references a missing ternary tensor: " + str(tensor_name))
        with safe_open(str(root / filename), framework="np") as reader:
            values = np.asarray(reader.get_tensor(tensor_name), dtype=np.float32).reshape(-1)
        for start in range(0, values.size, group_size):
            group = values[start:start + group_size]
            nonzero = group[np.nonzero(group)]
            if nonzero.size and not np.allclose(np.abs(nonzero), abs(float(nonzero[0])), rtol=1e-2, atol=1e-7):
                raise ValueError("A saved tensor is not ternary within group: " + tensor_name)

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
    """Ternarize eligible dense MLX matrices and write ordinary MLX safetensors.

    Source model must already be dequantized. Weights are processed one tensor
    at a time and output is sharded to bound peak host-memory use.
    """
    try:
        # safetensors.numpy maps BF16 through ml_dtypes; register the dtype
        # before importing its NumPy backend during shard writes.
        import importlib
        importlib.import_module("ml_dtypes")
        from safetensors import safe_open
    except Exception as exc:
        raise RuntimeError("Ternary MLX export requires safetensors and ml-dtypes for BF16 support.") from exc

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
        raise ValueError("No MLX safetensors weight files were found.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError("The Ternary MLX destination already exists and is not empty.")
    stage = Path(tempfile.mkdtemp(prefix=destination.name + ".ternary-mlx-tmp-", dir=destination.parent))
    temp_shards: list[Path] = []
    weight_map: dict[str, str] = {}
    buffer: dict[str, np.ndarray] = {}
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
        from safetensors.numpy import save_file
        shard_path = stage / ("forge-weights-" + str(len(temp_shards) + 1).zfill(5) + ".safetensors")
        save_file(buffer, str(shard_path), metadata={"format": "mlx"})
        temp_shards.append(shard_path)
        buffer = {}
        buffer_bytes = 0

    try:
        _copy_non_weight_files(source, stage)
        for shard_index, shard in enumerate(shards, 1):
            log("Ternary MLX: reading source shard " + str(shard_index) + "/" + str(len(shards)) + " (" + shard.name + ").")
            with safe_open(str(shard), framework="np") as reader:
                keys = list(reader.keys())
                key_set = set(keys)
                for key in keys:
                    if key.endswith(".scales") and key[:-len(".scales")] + ".weight" in key_set:
                        raise ValueError("Packed MLX tensors remain in the source. Re-export with MLX dequantization enabled.")
                for key in keys:
                    value = np.asarray(reader.get_tensor(key))
                    original_weight_bytes += int(value.nbytes)
                    if should_quantize_weight(key, value, preserve_embeddings, preserve_vision):
                        quant_input = value.astype(np.float32, copy=False)
                        packed, scales, _padding, stats = quantize_weight(
                            quant_input,
                            group_size=group_size,
                            threshold_factor=threshold_factor,
                            threshold_mode=threshold_mode,
                            return_stats=True,
                        )
                        decoded = dequantize_weight(packed, scales, tuple(int(d) for d in value.shape), group_size)
                        # Keep the original checkpoint dtype so MLX can load the
                        # normal tensors without any custom layer or runtime.
                        if _is_bfloat16(value.dtype):
                            ternary_value = decoded.astype(value.dtype)
                        elif value.dtype.kind == "f":
                            ternary_value = decoded.astype(value.dtype, copy=False)
                        else:
                            ternary_value = decoded.astype(np.float16)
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
                    buffer[key] = np.ascontiguousarray(ternary_value)
                    buffer_bytes += tensor_bytes
                    total_parameters += int(value.size)
                    output_weight_bytes += tensor_bytes
                    del value, ternary_value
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

        for temp_path, final_name in zip(temp_shards, final_names):
            # Map each key to its final ordinary safetensors shard.
            # The temporary mapping is recovered by reading the saved shard.
            with safe_open(str(stage / final_name), framework="np") as reader:
                for key in reader.keys():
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
            "storage": "ordinary safetensors shards; ternary values stored in the source floating-point dtype",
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

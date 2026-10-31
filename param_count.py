#!/usr/bin/env python3
"""Exact model parameter counts from weight-file headers, without loading weights.

Forge reports the exact number of parameters of the model a training run
produced, down to the single parameter, formatted with thousands separators
(1,544,320,000 -- never a rounded "1.5B"). Nothing here is estimated:

* Base-model weights are counted from safetensors headers only. Tensor
  data is never read, and no model is downloaded or loaded to count it.
* A 4-bit / 8-bit MLX model still has the same number of parameters as its
  unquantized shape: a packed uint32 tensor holds 32/bits values, and the
  per-group ``scales``/``biases`` tensors are quantization metadata, not
  model parameters, so they are unpacked (never counted as stored) and
  excluded. The ``quantization`` block of the model's config.json supplies
  ``bits`` and ``group_size``; without it a quantized model is reported as
  unknown rather than guessed.
* Tensors that share one storage range (tied weights, e.g. a tied
  embedding / output head stored once) are counted once, matching how a
  loaded model counts its parameters. Rotary ``inv_freq`` buffers are not
  parameters and are excluded.
* LoRA / DoRA adapters add parameters: total = base + adapter. A full
  fine-tune does not add parameters -- its adapter file holds the full
  weights -- so total = base for full fine-tuning.
* Remote CUDA runs never download base weights to this Mac, so the remote
  worker writes ``parameter_count.json`` next to the adapter it returns
  (counted from the loaded model on the GPU host). That file supplies the
  base count only when the base weights are not already cached locally;
  the adapter count always comes from the adapter file on this Mac.

Every failure is a ValueError with a plain reason. Callers must never let
a counting failure change a training run's status: an unknown count is
reported as unknown, never as an estimate.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

# Safetensors header size cap: headers are tensor metadata, not weights.
# A header larger than this is treated as malformed rather than read whole.
_MAX_HEADER_BYTES = 256 * 1024 * 1024

_DTYPE_ITEMSIZE = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U64": 8, "U32": 4, "U16": 2, "U8": 1,
    "BOOL": 1,
}

_PACKED_DTYPES = {"U32", "I32", "U8", "I8"}


def format_param_count(count: int) -> str:
    """Exact count with thousands separators, e.g. 1544320000 -> '1,544,320,000'."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("Parameter counts must be non-negative integers.")
    return f"{count:,}"


def _prod(shape: list[int]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


def read_safetensors_header(path: Path) -> dict[str, dict[str, Any]]:
    """Tensor metadata from one safetensors file, without reading tensor data."""
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path.name} is too short to be a safetensors file.")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len <= 0 or header_len > _MAX_HEADER_BYTES:
            raise ValueError(f"{path.name} has an implausible safetensors header size ({header_len} bytes).")
        raw = handle.read(header_len)
        if len(raw) != header_len:
            raise ValueError(f"{path.name} is truncated: its safetensors header is incomplete.")
        try:
            header = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError(f"{path.name} has an unreadable safetensors header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{path.name} has a safetensors header that is not a JSON object.")
    header.pop("__metadata__", None)
    # Offsets are relative to the tensor-data section (after the header),
    # so a file whose data section is shorter than a tensor's range is
    # truncated even when the file as a whole is longer than the offset.
    data_len = path.stat().st_size - 8 - header_len
    if data_len < 0:
        raise ValueError(f"{path.name} is truncated: its safetensors header is incomplete.")
    for name, info in header.items():
        if not isinstance(info, dict):
            raise ValueError(f"Tensor {name!r} in {path.name} has no metadata object.")
        dtype = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if dtype not in _DTYPE_ITEMSIZE:
            raise ValueError(f"Tensor {name!r} in {path.name} has unsupported dtype {dtype!r}.")
        if not isinstance(shape, list) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
            raise ValueError(f"Tensor {name!r} in {path.name} has an invalid shape {shape!r}.")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(isinstance(o, bool) or not isinstance(o, int) or o < 0 for o in offsets)
                or offsets[1] < offsets[0]):
            raise ValueError(f"Tensor {name!r} in {path.name} has invalid data offsets {offsets!r}.")
        if offsets[1] > data_len:
            raise ValueError(f"{path.name} is truncated: tensor {name!r} extends past the end of the file.")
    return header


def _quantization_from_config(config: dict[str, Any] | None) -> tuple[int, int] | None:
    """(bits, group_size) from an MLX-style config, or None when unquantized."""
    if not isinstance(config, dict):
        return None
    quant = config.get("quantization")
    if not isinstance(quant, dict):
        return None
    bits = quant.get("bits")
    group_size = quant.get("group_size")
    if isinstance(bits, bool) or not isinstance(bits, int) or bits <= 0 or bits > 32:
        raise ValueError("config.json quantization bits must be a positive integer no larger than 32.")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError("config.json quantization group_size must be a positive integer.")
    return bits, group_size


def _scales_candidates(weight_name: str) -> list[str]:
    """Names under which a quantized weight's scales/biases may be stored.

    MLX models use both ``<layer>.weight.scales`` and ``<layer>.scales``
    (with the weight stored as ``<layer>.weight``), so both are recognised.
    """
    candidates = [weight_name + ".scales"]
    if weight_name.endswith(".weight"):
        candidates.append(weight_name[: -len(".weight")] + ".scales")
    return candidates


def _biases_candidates(weight_name: str) -> list[str]:
    candidates = [weight_name + ".biases"]
    if weight_name.endswith(".weight"):
        candidates.append(weight_name[: -len(".weight")] + ".biases")
    return candidates


def _resolve_quantization(header: dict[str, dict[str, Any]], config: dict[str, Any] | None, label: str) -> tuple[dict[str, tuple[int, int]], set[str]]:
    """Quantized weights and their scales/biases auxiliaries in a header.

    The header may span several shards: a quantized weight's scales may
    live in a different shard from the weight itself, so quantization is
    resolved against the merged header, never one file alone. Returns
    ({tensor: (bits, logical last dimension)}, {auxiliary tensor names}).
    """
    quantization = _quantization_from_config(config)

    auxiliary: set[str] = set()
    quantized: dict[str, tuple[int, int]] = {}
    for name, info in header.items():
        scales_names = _scales_candidates(name)
        biases_names = _biases_candidates(name)
        scales = next((header[n] for n in scales_names if n in header), None)
        biases = next((header[n] for n in biases_names if n in header), None)
        if scales is None and biases is None:
            continue
        # A scales/biases pair only means "quantized" for a packed integer
        # weight. A float weight with such siblings is a format Forge does
        # not recognise, so it fails closed instead of guessing.
        if info["dtype"] not in _PACKED_DTYPES:
            raise ValueError(
                f"Tensor {name!r} in {label} has scales/biases siblings but dtype "
                f"{info['dtype']!r}; Forge cannot tell how its parameters are packed."
            )
        if quantization is None:
            raise ValueError(
                f"Tensor {name!r} in {label} is quantized, but config.json has no "
                "quantization bits/group_size, so its parameter count cannot be determined exactly."
            )
        bits, group_size = quantization
        if len(info["shape"]) < 1:
            raise ValueError(f"Quantized tensor {name!r} in {label} has no dimensions.")
        packed_last = info["shape"][-1]
        if (packed_last * 32) % bits:
            raise ValueError(f"Quantized tensor {name!r} in {label} has a packed width that is not a whole number of values.")
        logical_last_from_packed = packed_last * 32 // bits
        if scales is not None:
            if len(scales["shape"]) < 1:
                raise ValueError(f"Scales for tensor {name!r} in {label} have no dimensions.")
            logical_last_from_scales = scales["shape"][-1] * group_size
            if logical_last_from_scales != logical_last_from_packed:
                raise ValueError(
                    f"Quantized tensor {name!r} in {label} disagrees with its scales "
                    f"about its logical width ({logical_last_from_packed} vs {logical_last_from_scales})."
                )
        quantized[name] = (bits, logical_last_from_packed)
        for sibling in scales_names + biases_names:
            if sibling in header:
                auxiliary.add(sibling)
    return quantized, auxiliary


def _count_tensors(
    header: dict[str, dict[str, Any]],
    config: dict[str, Any] | None,
    label: str,
    quantized: dict[str, tuple[int, int]] | None = None,
    auxiliary: set[str] | None = None,
) -> int:
    """Exact logical parameter count of one safetensors file's header.

    Quantization is resolved by the caller when the header spans shards
    (see _resolve_quantization); otherwise it is resolved from this
    header alone. Duplicate storage is deduplicated within this file
    only: data offsets are per-file, so two shards legitimately reuse
    the same offset range. Scales/biases tensors, rotary inv_freq
    buffers, and tied weights stored once are not counted twice or at all.
    """
    if quantized is None or auxiliary is None:
        quantized, auxiliary = _resolve_quantization(header, config, label)

    total = 0
    seen_storage: set[tuple[str, tuple[int, ...], tuple[int, int]]] = set()
    for name, info in header.items():
        if name in auxiliary:
            continue
        if name.endswith(".inv_freq") or name == "inv_freq":
            continue
        storage = (info["dtype"], tuple(info["shape"]), tuple(info["data_offsets"]))
        if storage in seen_storage:
            continue
        seen_storage.add(storage)
        if name in quantized:
            _bits, logical_last = quantized[name]
            total += _prod(info["shape"][:-1]) * logical_last
        else:
            total += _prod(info["shape"])
    return total


def count_safetensors_file(path: Path, config: dict[str, Any] | None = None) -> int:
    """Exact logical parameter count of one safetensors file."""
    header = read_safetensors_header(path)
    return _count_tensors(header, config, path.name)


def _load_config(model_dir: Path) -> dict[str, Any] | None:
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"config.json in {model_dir} could not be read: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"config.json in {model_dir} is not a JSON object.")
    return config


def count_safetensors_dir(model_dir: Path) -> int:
    """Exact parameter count of every safetensors weight file in a model folder.

    Sharded models are counted through ``model.safetensors.index.json``
    when present, so each tensor is counted once even if shards are listed
    in several places. Adapter weight files in the same folder are skipped:
    they are not base-model weights.
    """
    if not model_dir.is_dir():
        raise ValueError(f"Model folder {model_dir} does not exist.")
    config = _load_config(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    shard_names: list[str] = []
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"model.safetensors.index.json in {model_dir} could not be read: {exc}") from exc
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"model.safetensors.index.json in {model_dir} has no weight map.")
        for shard in dict.fromkeys(weight_map.values()):
            if not isinstance(shard, str) or not shard:
                raise ValueError(f"model.safetensors.index.json in {model_dir} lists an invalid shard name.")
            shard_names.append(shard)
    else:
        shard_names = sorted(p.name for p in model_dir.glob("*.safetensors") if p.is_file())

    shard_names = [name for name in shard_names
                   if name not in {"adapters.safetensors", "adapter_model.safetensors"}]
    if not shard_names:
        raise ValueError(f"No safetensors weight files found in {model_dir}.")

    headers: list[dict[str, dict[str, Any]]] = []
    merged: dict[str, dict[str, Any]] = {}
    for shard_name in shard_names:
        shard_path = model_dir / shard_name
        if shard_path.parent != model_dir:
            raise ValueError(f"Shard {shard_name!r} escapes the model folder {model_dir}.")
        if not shard_path.is_file():
            raise ValueError(f"Shard {shard_name!r} listed for {model_dir} is missing.")
        header = read_safetensors_header(shard_path)
        headers.append(header)
        for name, info in header.items():
            if name in merged:
                raise ValueError(f"Tensor {name!r} appears in more than one shard of {model_dir}.")
            merged[name] = info
    quantized, auxiliary = _resolve_quantization(merged, config, str(model_dir))
    total = sum(
        _count_tensors(header, config, str(model_dir), quantized, auxiliary)
        for header in headers
    )
    if total <= 0:
        raise ValueError(f"No parameters found in the safetensors weights in {model_dir}.")
    return total


def count_adapter_dir(adapter_dir: Path) -> int:
    """Exact parameter count of the finished adapter file in a run folder.

    Only the final adapter file counts: intermediate checkpoints (files
    whose names do not match exactly) are never included.
    """
    if not adapter_dir.is_dir():
        raise ValueError(f"Adapter folder {adapter_dir} does not exist.")
    for filename in ("adapters.safetensors", "adapter_model.safetensors"):
        candidate = adapter_dir / filename
        if candidate.is_file():
            count = count_safetensors_file(candidate)
            if count <= 0:
                raise ValueError(f"Adapter file {filename} in {adapter_dir} contains no parameters.")
            return count
    raise ValueError(
        f"No adapter weights file (adapters.safetensors or adapter_model.safetensors) in {adapter_dir}."
    )


def resolve_base_model_dir(model_id: str, hub_cache_root: Path, models_dir: Path) -> Path | None:
    """Folder holding a cached base model's weights, or None if not cached.

    A filesystem path is used as-is. Otherwise the Hugging Face hub cache
    is searched (one snapshot folder is chosen: the one with weights and a
    config, most recently modified first), then Forge's own model folders.
    """
    if not model_id:
        return None
    candidate = Path(model_id).expanduser()
    if candidate.is_dir():
        return candidate
    encoded = "models--" + model_id.replace("/", "--")
    entry = hub_cache_root / encoded
    snapshots = entry / "snapshots"
    if snapshots.is_dir():
        options = []
        for snapshot in snapshots.iterdir():
            if not snapshot.is_dir():
                continue
            has_weights = any(p.is_file() and p.suffix == ".safetensors" for p in snapshot.iterdir())
            has_config = (snapshot / "config.json").is_file()
            if has_weights or has_config:
                options.append((has_weights and has_config, snapshot.stat().st_mtime, snapshot))
        if options:
            options.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return options[0][2]
    local = models_dir / model_id
    if local.is_dir():
        return local
    # Forge model folders are named by output name, not repo id; a folder
    # whose name is the last segment of the id is the same model only when
    # it is the only such folder, which cannot be told from the name alone,
    # so it is not guessed here.
    return None


def _read_remote_count_file(adapter_dir: Path) -> dict[str, Any] | None:
    """Validate the remote worker's parameter_count.json, or return None."""
    path = adapter_dir / "parameter_count.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    base = data.get("base_parameters")
    adapter = data.get("adapter_parameters")
    if isinstance(base, bool) or not isinstance(base, int) or base <= 0:
        return None
    if isinstance(adapter, bool) or not isinstance(adapter, int) or adapter < 0:
        return None
    return {"base_parameters": base, "adapter_parameters": adapter}


def count_model_parameters(
    model_id: str,
    adapter_dir: Path,
    fine_tune_type: str | None,
    hub_cache_root: Path,
    models_dir: Path,
) -> dict[str, Any]:
    """Exact counts for a finished training run, or an explained unknown.

    Returns base / adapter / total counts (ints, or None when unknown),
    a source label, and ``parameter_count_error`` (None on success). The
    total is only set when every part it depends on is known exactly.
    """
    errors: list[str] = []
    base: int | None = None
    adapter: int | None = None
    source_parts: list[str] = []

    # The remote worker's sidecar is only a fallback: the adapter count
    # always comes from the adapter file on this Mac when that file can
    # be counted, and the base count from local weights when they are
    # cached here. The sidecar rescues runs whose base weights never
    # reached this Mac (remote CUDA) or whose adapter is not safetensors.
    remote = _read_remote_count_file(adapter_dir)
    try:
        adapter = count_adapter_dir(adapter_dir)
        source_parts.append("adapter safetensors headers")
    except ValueError as exc:
        errors.append(str(exc))
        if remote is not None:
            adapter = remote["adapter_parameters"]
            source_parts.append("remote worker parameter count")

    base_dir = resolve_base_model_dir(model_id, hub_cache_root, models_dir)
    if base_dir is not None:
        try:
            base = count_safetensors_dir(base_dir)
            source_parts.append("base-model safetensors headers")
        except ValueError as exc:
            errors.append(str(exc))
            base = None
    if base is None and remote is not None:
        base = remote["base_parameters"]
        source_parts.append("remote worker parameter count")
    if base is None:
        errors.append(
            f"Base model {model_id!r} is not cached on this Mac, so its weights "
            "cannot be counted without downloading them."
        )

    if base is None:
        total = None
    elif fine_tune_type == "full":
        # Full fine-tuning rewrites the base weights in place; the adapter
        # file holds those same weights, so adding it would double-count.
        total = base
    elif adapter is None:
        total = None
    else:
        total = base + adapter

    if total is None and not errors:
        errors.append("Parameter count could not be determined exactly.")
    return {
        "base_parameters": base,
        "adapter_parameters": adapter,
        "total_parameters": total,
        "parameter_count_source": " + ".join(source_parts) if total is not None else None,
        "parameter_count_error": None if total is not None else "; ".join(errors),
    }


def count_summary(counts: dict[str, Any], fine_tune_type: str | None) -> str:
    """One plain-language line for a run log, using only exact counts."""
    total = counts.get("total_parameters")
    if total is None:
        return "Parameter count unavailable: " + str(counts.get("parameter_count_error") or "unknown reason")
    base = counts.get("base_parameters")
    adapter = counts.get("adapter_parameters")
    if fine_tune_type == "full":
        return f"Model parameters: {format_param_count(total)} (full fine-tune of a {format_param_count(base)}-parameter base model)"
    return (
        f"Model parameters: {format_param_count(total)} "
        f"(base {format_param_count(base)} + adapter {format_param_count(adapter)})"
    )

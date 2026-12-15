"""Structural analysis and safe transformer-layer surgery for Forge Neural Playground.

The analyzer reads Safetensors headers and samples a small number of actual floating-point
weight values. It never loads a complete model for inspection. Saving writes a new
checkpoint by copying the raw Safetensors tensor byte ranges, reindexing retained
transformer blocks, and updating the model config. The original checkpoint is immutable.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

_HEADER_LIMIT = 100 * 1024 * 1024
_COPY_CHUNK = 4 * 1024 * 1024
_DTYPE_BYTES = {
    "BOOL": 1, "I8": 1, "U8": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
    "F8_E4M3": 1, "F8_E5M2": 1, "F8_E4M3FN": 1, "F8_E4M3FNUZ": 1, "F8_E5M2FNUZ": 1,
}
_FLOAT_DTYPES = {"F16", "BF16", "F32"}
_LAYER_RE = re.compile(
    r"^(?P<prefix>(?:[A-Za-z0-9_-]+\.){0,5})(?P<container>layers|h|blocks)\."
    r"(?P<index>\d+)\.(?P<tail>.+)$"
)
_ROLE_HINTS = (
    ("q_proj", "Query projection", "Creates query vectors used to retrieve relevant token context."),
    ("k_proj", "Key projection", "Creates key vectors compared with queries during attention."),
    ("v_proj", "Value projection", "Creates value vectors mixed by attention weights."),
    ("o_proj", "Attention output projection", "Projects the attention result back into the model hidden space."),
    ("gate_proj", "MLP gate projection", "Controls which feed-forward features pass through."),
    ("up_proj", "MLP up projection", "Expands hidden features inside the feed-forward block."),
    ("down_proj", "MLP down projection", "Projects expanded feed-forward features back to hidden size."),
    ("input_layernorm", "Input normalization", "Normalizes the block input before attention."),
    ("post_attention_layernorm", "Post-attention normalization", "Normalizes the residual stream before feed-forward processing."),
    ("embed_tokens", "Token embeddings", "Maps token IDs into learned hidden vectors."),
    ("lm_head", "Language-model output head", "Projects final hidden vectors to vocabulary logits."),
    ("rotary_emb", "Rotary position encoding", "Supplies position-dependent rotations for attention."),
    ("self_attn", "Self-attention", "Mixes information across token positions."),
    ("mlp", "Feed-forward network", "Applies per-token learned nonlinear transformations."),
    ("norm", "Normalization", "Stabilizes hidden-state scale between transformations."),
)


def _product(shape: list[int] | tuple[int, ...]) -> int:
    result = 1
    for dim in shape:
        result *= int(dim)
    return result


def read_safetensors_header(path: str | Path) -> dict[str, Any]:
    """Read and validate one Safetensors header without loading its tensor payloads."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError("Model weight shards must be regular files, not symlinks.")
    file_size = file_path.stat().st_size
    with file_path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("Safetensors shard is truncated: " + file_path.name)
        header_length = struct.unpack("<Q", prefix)[0]
        if header_length <= 1 or header_length > _HEADER_LIMIT or 8 + header_length > file_size:
            raise ValueError("Safetensors header length is invalid: " + file_path.name)
        raw_header = handle.read(header_length)
    try:
        header = json.loads(raw_header.decode("utf-8").rstrip(" "))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Safetensors header is not valid JSON: " + file_path.name) from exc
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be an object.")
    data_start = 8 + header_length
    for name, item in header.items():
        if name == "__metadata__":
            if not isinstance(item, dict):
                raise ValueError("Safetensors metadata must be an object.")
            continue
        if not isinstance(name, str) or not isinstance(item, dict):
            raise ValueError("Safetensors tensor entries must be objects.")
        dtype = str(item.get("dtype") or "")
        shape = item.get("shape")
        offsets = item.get("data_offsets")
        if dtype not in _DTYPE_BYTES or not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError("Safetensors tensor metadata is unsupported: " + name)
        if any(not isinstance(dim, int) or dim < 0 for dim in shape):
            raise ValueError("Safetensors tensor shape is invalid: " + name)
        start, end = offsets
        if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end < start:
            raise ValueError("Safetensors tensor offsets are invalid: " + name)
        expected = _product(shape) * _DTYPE_BYTES[dtype]
        if end - start != expected or data_start + end > file_size:
            raise ValueError("Safetensors tensor byte length does not match its shape: " + name)
    return {"path": file_path, "header": header, "data_start": data_start, "file_size": file_size}


def _weight_shards(model_dir: Path) -> tuple[list[dict[str, Any]], Path | None, dict[str, str]]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("The model's Safetensors index is unreadable.") from exc
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("The model's Safetensors index has no weight_map.")
        files = sorted(set(str(value) for value in weight_map.values()))
        shards = []
        for filename in files:
            relative = Path(filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("The model's weight index contains an unsafe shard path.")
            shard_path = (model_dir / relative).resolve()
            if not shard_path.is_file():
                raise ValueError("The model's weight index references a missing shard.")
            shards.append(read_safetensors_header(shard_path))
        return shards, index_path, {str(key): str(value) for key, value in weight_map.items()}

    files = sorted(path for path in model_dir.glob("*.safetensors") if path.is_file() and not path.is_symlink())
    if not files:
        raise ValueError("No .safetensors model weights were found in this local checkpoint.")
    if len(files) > 1:
        raise ValueError("A multi-shard checkpoint must include model.safetensors.index.json.")
    shard = read_safetensors_header(files[0])
    return [shard], None, {key: files[0].name for key in shard["header"] if key != "__metadata__"}


def _layer_count(config: dict[str, Any]) -> tuple[int, str]:
    for container_name, container in (("config", config), ("text_config", config.get("text_config"))):
        if not isinstance(container, dict):
            continue
        for key in ("num_hidden_layers", "n_layer", "n_layers", "num_layers"):
            value = container.get(key)
            if isinstance(value, int) and value > 0:
                return value, container_name + "." + key if container_name != "config" else key
    raise ValueError("This model config does not declare a supported transformer layer count.")


def _detect_layer_prefix(config: dict[str, Any], shards: list[dict[str, Any]]) -> tuple[str, int, str]:
    count, config_field = _layer_count(config)
    candidates: dict[str, set[int]] = {}
    for shard in shards:
        for key in shard["header"]:
            if key == "__metadata__":
                continue
            match = _LAYER_RE.match(key)
            if not match:
                continue
            prefix = match.group("prefix") + match.group("container") + "."
            lowered = prefix.lower()
            if any(part in lowered for part in ("vision", "visual", "image", "audio")):
                continue
            candidates.setdefault(prefix, set()).add(int(match.group("index")))
    complete = [(prefix, indices) for prefix, indices in candidates.items()
                if indices == set(range(count))]
    if not complete:
        found = sorted({index for values in candidates.values() for index in values})
        raise ValueError(
            "Could not map all configured transformer blocks to Safetensors keys. "
            "Expected " + str(count) + " blocks; found layer indices " + str(found[:40]) + "."
        )
    if len(complete) > 1:
        preferred = (
            "language_model.model.layers.", "model.layers.", "transformer.h.",
            "gpt_neox.layers.", "model.decoder.layers.", "decoder.layers.",
            "transformer.blocks.", "layers.",
        )
        complete.sort(key=lambda item: (
            preferred.index(item[0]) if item[0] in preferred else len(preferred) + len(item[0]),
            len(item[0]),
        ))
        if len(complete) > 1:
            first_rank = (preferred.index(complete[0][0]) if complete[0][0] in preferred else None)
            second_rank = (preferred.index(complete[1][0]) if complete[1][0] in preferred else None)
            if first_rank is None and second_rank is None:
                raise ValueError("The checkpoint contains multiple possible transformer stacks; choose a supported text-only architecture.")
            if first_rank is not None and second_rank is not None and first_rank == second_rank:
                raise ValueError("The checkpoint contains ambiguous transformer stacks.")
    return complete[0][0], count, config_field


def _role_for_tensor(name: str) -> tuple[str, str, str]:
    lower = name.lower()
    for marker, title, description in _ROLE_HINTS:
        if marker in lower:
            if marker in {"q_proj", "k_proj", "v_proj", "o_proj", "self_attn"}:
                return "attention", title, description
            if marker in {"gate_proj", "up_proj", "down_proj", "mlp"}:
                return "feed_forward", title, description
            if marker in {"input_layernorm", "post_attention_layernorm", "norm"}:
                return "normalization", title, description
            if marker == "embed_tokens":
                return "embeddings", title, description
            if marker == "lm_head":
                return "output", title, description
            if marker == "rotary_emb":
                return "position", title, description
    if any(token in lower for token in ("self_attn", "attention", "attn")):
        return "attention", "Attention tensor", "Part of the block's token-mixing attention operation."
    if any(token in lower for token in ("mlp", "feed_forward", "ffn", "fc1", "fc2")):
        return "feed_forward", "Feed-forward tensor", "Part of the block's per-token feed-forward transformation."
    if "norm" in lower or "layernorm" in lower:
        return "normalization", "Normalization tensor", "Controls hidden-state normalization."
    return "other", "Other tensor", "A model tensor not classified by the current architecture rule set."


def _tensor_records(shards: list[dict[str, Any]], layer_prefix: str) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any]]:
    all_records: list[dict[str, Any]] = []
    layers: dict[int, dict[str, Any]] = {}
    global_groups: dict[str, dict[str, Any]] = {}
    for shard in shards:
        for key, value in shard["header"].items():
            if key == "__metadata__":
                continue
            shape = [int(dim) for dim in value["shape"]]
            parameters = _product(shape)
            dtype = str(value["dtype"])
            record = {
                "name": key, "shape": shape, "dtype": dtype,
                "parameters": parameters, "bytes": int(value["data_offsets"][1]) - int(value["data_offsets"][0]),
                "shard": shard["path"].name, "path": str(shard["path"]),
                "data_start": shard["data_start"], "offsets": value["data_offsets"],
            }
            match = _LAYER_RE.match(key)
            if match and match.group("prefix") + match.group("container") + "." == layer_prefix:
                index = int(match.group("index"))
                component, title, description = _role_for_tensor(match.group("tail"))
                record.update({"layer": index, "component": component, "component_title": title, "description": description})
                layer = layers.setdefault(index, {
                    "index": index, "parameter_count": 0, "tensor_count": 0,
                    "components": {}, "tensors": [],
                })
                layer["parameter_count"] += parameters
                layer["tensor_count"] += 1
                group = layer["components"].setdefault(component, {
                    "id": component, "label": title if component not in {"attention", "feed_forward", "normalization"} else {
                        "attention": "Self-attention", "feed_forward": "Feed-forward", "normalization": "Normalization"
                    }[component],
                    "parameter_count": 0, "tensor_count": 0,
                })
                group["parameter_count"] += parameters
                group["tensor_count"] += 1
                layer["tensors"].append({
                    "name": key, "shape": shape, "dtype": dtype, "parameters": parameters,
                    "component": component, "description": description,
                })
            else:
                component, title, description = _role_for_tensor(key)
                if component == "other":
                    continue
                group = global_groups.setdefault(component, {
                    "id": component, "label": title, "parameter_count": 0, "tensor_count": 0,
                    "description": description,
                })
                group["parameter_count"] += parameters
                group["tensor_count"] += 1
            all_records.append(record)
    return all_records, layers, global_groups


def analyze_model_directory(model_dir: str | Path, model_name: str = "") -> dict[str, Any]:
    root = Path(model_dir).expanduser().resolve()
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Choose a local model directory.")
    if (root / "adapter_config.json").is_file():
        raise ValueError("This is an unfused PEFT adapter. Select its base model or export a fused checkpoint first.")
    config_path = root / "config.json"
    if not config_path.is_file():
        raise ValueError("The selected model does not contain config.json.")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("The model config.json is not readable.") from exc
    if not isinstance(config, dict):
        raise ValueError("The model config.json must contain an object.")
    if config.get("vision_config") or config.get("audio_config"):
        raise ValueError("The current structural editor supports text transformer stacks. Multimodal surgery is not enabled for this architecture.")
    shards, index_path, weight_map = _weight_shards(root)
    layer_prefix, count, count_field = _detect_layer_prefix(config, shards)
    records, layers, globals_map = _tensor_records(shards, layer_prefix)
    if set(layers) != set(range(count)):
        raise ValueError("The checkpoint tensor map is incomplete for its configured transformer depth.")
    total_parameters = sum(record["parameters"] for record in records)
    dtype_counts: dict[str, int] = {}
    for record in records:
        dtype_counts[record["dtype"]] = dtype_counts.get(record["dtype"], 0) + record["parameters"]
    cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    architecture = {
        "model_type": config.get("model_type") or cfg.get("model_type"),
        "architectures": config.get("architectures", []),
        "hidden_size": cfg.get("hidden_size"),
        "intermediate_size": cfg.get("intermediate_size"),
        "num_attention_heads": cfg.get("num_attention_heads"),
        "num_key_value_heads": cfg.get("num_key_value_heads"),
        "head_dim": cfg.get("head_dim"),
        "vocab_size": cfg.get("vocab_size"),
        "max_position_embeddings": cfg.get("max_position_embeddings"),
        "tie_word_embeddings": config.get("tie_word_embeddings", cfg.get("tie_word_embeddings")),
        "num_hidden_layers": count,
        "layer_config_field": count_field,
    }
    nodes = []
    global_order = ("embeddings", "position", "output", "normalization")
    for key in global_order:
        if key in globals_map:
            item = globals_map[key]
            nodes.append({
                "id": "global-" + key, "kind": "global", "label": item["label"],
                "description": item["description"], "parameter_count": item["parameter_count"],
                "tensor_count": item["tensor_count"], "locked": True,
            })
    layer_payload = []
    for index in range(count):
        item = layers[index]
        components = sorted(item["components"].values(), key=lambda value: value["parameter_count"], reverse=True)
        node = {
            "id": "layer-" + str(index), "kind": "transformer_block",
            "label": "Transformer block " + str(index + 1),
            "description": "A residual transformer block containing token attention and feed-forward projections.",
            "index": index, "parameter_count": item["parameter_count"],
            "tensor_count": item["tensor_count"], "components": components,
            "tensors": sorted(item["tensors"], key=lambda value: value["parameters"], reverse=True),
            "keep": True,
        }
        layer_payload.append(node)
        nodes.append(node)
    if "normalization" in globals_map and not any(node["id"] == "global-normalization" for node in nodes):
        item = globals_map["normalization"]
        nodes.append({"id": "global-final-norm", "kind": "global", "label": "Final normalization",
                      "description": item["description"], "parameter_count": item["parameter_count"],
                      "tensor_count": item["tensor_count"], "locked": True})
    return {
        "model_name": model_name or root.name, "model_path": str(root),
        "config_path": str(config_path), "model_type": architecture["model_type"],
        "architecture": architecture, "layer_prefix": layer_prefix,
        "layer_count": count, "total_parameters": total_parameters,
        "dtype_parameters": dtype_counts, "shard_count": len(shards),
        "weight_file_count": len(shards), "has_index": bool(index_path),
        "global_nodes": [node for node in nodes if node["kind"] == "global"],
        "layers": layer_payload, "nodes": nodes,
        "analysis_method": "Safetensors tensor-name, shape, and config inspection; no model weights were loaded into accelerator memory.",
    }


def _decode_value(raw: bytes, dtype: str) -> float | None:
    try:
        if dtype == "F32":
            return float(struct.unpack("<f", raw)[0])
        if dtype == "F16":
            return float(struct.unpack("<e", raw)[0])
        if dtype == "BF16":
            bits = struct.unpack("<H", raw)[0] << 16
            return float(struct.unpack("<f", struct.pack("<I", bits))[0])
    except (struct.error, OverflowError):
        return None
    return None


def _sample_tensor(record: dict[str, Any], sample_count: int = 16) -> list[float]:
    dtype = record["dtype"]
    width = _DTYPE_BYTES.get(dtype)
    if dtype not in _FLOAT_DTYPES or not width:
        return []
    shape = record["shape"]
    if len(shape) != 2:
        return []
    count = _product(shape)
    if count < 32:
        return []
    start, end = record["offsets"]
    sample_total = min(sample_count, count)
    indices = sorted({min(count - 1, int((slot + 0.5) * count / sample_total)) for slot in range(sample_total)})
    output = []
    with Path(record["path"]).open("rb") as handle:
        for index in indices:
            handle.seek(record["data_start"] + start + index * width)
            raw = handle.read(width)
            value = _decode_value(raw, dtype) if len(raw) == width else None
            if value is not None and math.isfinite(value):
                output.append(value)
    return output


def _cosine(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 4:
        return None
    dot = sum(a * b for a, b in zip(left, right))
    norm_a = math.sqrt(sum(a * a for a in left))
    norm_b = math.sqrt(sum(b * b for b in right))
    if norm_a <= 1e-20 or norm_b <= 1e-20:
        return None
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def optimize_architecture(model_dir: str | Path, model_name: str = "") -> dict[str, Any]:
    analysis = analyze_model_directory(model_dir, model_name)
    layers = analysis["layers"]
    if len(layers) < 3:
        return {
            "suggestions": [], "candidate_removals": [],
            "message": "At least three transformer blocks are required for conservative redundancy analysis.",
            "method": "Sampled cosine similarity between corresponding two-dimensional floating-point weights in adjacent blocks.",
        }
    shards, _, _ = _weight_shards(Path(model_dir).expanduser().resolve())
    prefix = analysis["layer_prefix"]
    records, _, _ = _tensor_records(shards, prefix)
    by_layer: dict[int, dict[str, dict[str, Any]]] = {index: {} for index in range(len(layers))}
    for record in records:
        if "layer" not in record or len(record["shape"]) != 2:
            continue
        if record["dtype"] not in _FLOAT_DTYPES:
            continue
        match = _LAYER_RE.match(record["name"])
        if not match:
            continue
        suffix = match.group("tail")
        by_layer[record["layer"]][suffix] = record

    adjacent: dict[int, list[float]] = {index: [] for index in range(len(layers))}
    pairs = []
    for index in range(len(layers) - 1):
        common = set(by_layer[index]) & set(by_layer[index + 1])
        selected = sorted(
            (suffix for suffix in common),
            key=lambda suffix: _product(by_layer[index][suffix]["shape"]),
            reverse=True,
        )[:4]
        values = []
        for suffix in selected:
            left = _sample_tensor(by_layer[index][suffix])
            right = _sample_tensor(by_layer[index + 1][suffix])
            similarity = _cosine(left, right)
            if similarity is not None:
                values.append(similarity)
        if values:
            mean = sum(values) / len(values)
            pairs.append({"left": index, "right": index + 1, "similarity": round(mean, 5),
                          "sampled_projections": len(values)})
            adjacent[index].append(mean)
            adjacent[index + 1].append(mean)

    candidates = []
    for index in range(1, len(layers) - 1):
        scores = adjacent[index]
        if not scores:
            continue
        score = max(scores)
        if score >= 0.985:
            candidates.append({
                "layer": index, "redundancy_score": round(score, 5),
                "recommended_action": "Review removing block " + str(index + 1),
                "reason": "Its sampled weight projections are highly correlated with an adjacent block.",
            })
    candidates.sort(key=lambda item: item["redundancy_score"], reverse=True)
    maximum = max(1, len(layers) // 10)
    candidates = candidates[:maximum]
    return {
        "suggestions": candidates, "candidate_removals": [item["layer"] for item in candidates],
        "adjacent_comparisons": pairs,
        "method": "Compare up to four largest matching 2-D F16/BF16/F32 projections per adjacent block using 16 evenly spaced weight samples per tensor.",
        "limitation": "Weight correlation is a structural heuristic, not proof that a block is behaviorally redundant. Validate the saved model with perplexity and task benchmarks.",
        "message": ("Found " + str(len(candidates)) + " conservative candidate(s)." if candidates
                    else "No adjacent blocks met the high-similarity threshold. Keep the current depth or prune manually."),
    }


def _write_pruned_shard(source: dict[str, Any], destination: Path,
                        keep_map: dict[int, int], layer_prefix: str) -> dict[str, Any]:
    header = source["header"]
    retained: list[tuple[str, str, dict[str, Any]]] = []
    for key, value in header.items():
        if key == "__metadata__":
            continue
        match = _LAYER_RE.match(key)
        output_key = key
        if match and match.group("prefix") + match.group("container") + "." == layer_prefix:
            old_index = int(match.group("index"))
            if old_index not in keep_map:
                continue
            output_key = layer_prefix + str(keep_map[old_index]) + "." + match.group("tail")
        retained.append((key, output_key, value))
    if not retained:
        return {"path": None, "weight_map": {}, "total_size": 0}

    output_header: dict[str, Any] = {}
    if isinstance(header.get("__metadata__"), dict):
        output_header["__metadata__"] = header["__metadata__"]
    new_weight_map: dict[str, str] = {}
    offset = 0
    for old_key, new_key, value in retained:
        if new_key in new_weight_map:
            raise ValueError("Layer reindexing created a duplicate weight key: " + new_key)
        spec = dict(value)
        begin, end = value["data_offsets"]
        size = int(end) - int(begin)
        spec["data_offsets"] = [offset, offset + size]
        output_header[new_key] = spec
        offset += size
        new_weight_map[new_key] = destination.name

    encoded = json.dumps(output_header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - (len(encoded) % 8)) % 8)
    stage_path = destination.with_suffix(destination.suffix + ".tmp")
    with Path(source["path"]).open("rb") as src, stage_path.open("wb") as dst:
        dst.write(struct.pack("<Q", len(encoded)))
        dst.write(encoded)
        for old_key, _, value in retained:
            begin, end = value["data_offsets"]
            src.seek(source["data_start"] + int(begin))
            remaining = int(end) - int(begin)
            while remaining:
                chunk = src.read(min(_COPY_CHUNK, remaining))
                if not chunk:
                    raise ValueError("A source Safetensors tensor ended unexpectedly: " + old_key)
                dst.write(chunk)
                remaining -= len(chunk)
    stage_path.replace(destination)
    return {"path": destination, "weight_map": new_weight_map, "total_size": offset}


def prune_model_directory(source_dir: str | Path, output_dir: str | Path,
                          keep_layers: list[int], model_name: str = "") -> dict[str, Any]:
    """Create an actual shallower checkpoint by pruning and reindexing transformer layers."""
    source = Path(source_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not source.is_dir() or source.is_symlink():
        raise ValueError("The source model directory is unavailable.")
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("The new model path must be separate from the source model path.")
    analysis = analyze_model_directory(source, model_name)
    layer_count = analysis["layer_count"]
    if not isinstance(keep_layers, list) or not keep_layers:
        raise ValueError("Keep at least one transformer block.")
    if any(not isinstance(index, int) or isinstance(index, bool) or index < 0 or index >= layer_count for index in keep_layers):
        raise ValueError("The selected transformer block list contains an invalid index.")
    if keep_layers != sorted(set(keep_layers)):
        raise ValueError("Retained transformer blocks must remain in their original order without duplicates.")
    if len(keep_layers) == layer_count:
        raise ValueError("Select at least one block to remove before saving a new model.")
    stage_parent = destination.parent
    stage_parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("The output model directory already exists.")
    stage = Path(tempfile.mkdtemp(prefix=destination.name + ".neural-tmp-", dir=stage_parent))
    try:
        source_shards, source_index, _ = _weight_shards(source)
        source_weight_names = {shard["path"].resolve() for shard in source_shards}
        for path in source.rglob("*"):
            relative = path.relative_to(source)
            if path.is_symlink() and not path.exists():
                continue
            if path.is_dir():
                (stage / relative).mkdir(parents=True, exist_ok=True)
                continue
            if path.resolve() in source_weight_names or path.name == "model.safetensors.index.json":
                continue
            # Never copy stray/unindexed weight shards beside the new, authoritative index.
            if path.suffix == ".safetensors":
                continue
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target, follow_symlinks=True)

        keep_map = {old: new for new, old in enumerate(keep_layers)}
        output_shards: list[str] = []
        final_weight_map: dict[str, str] = {}
        total_size = 0
        for index, source_shard in enumerate(source_shards, 1):
            temporary = stage / ("neural-part-" + str(index).zfill(5) + ".safetensors")
            result = _write_pruned_shard(source_shard, temporary, keep_map, analysis["layer_prefix"])
            if result["path"] is None:
                continue
            output_shards.append(temporary.name)
            final_weight_map.update(result["weight_map"])
            total_size += int(result["total_size"])
        if not output_shards or not final_weight_map:
            raise ValueError("Pruning produced no model weights.")
        final_names = []
        shard_count = len(output_shards)
        for index, temporary_name in enumerate(output_shards, 1):
            final_name = (
                "model.safetensors" if shard_count == 1
                else "model-" + str(index).zfill(5) + "-of-" + str(shard_count).zfill(5) + ".safetensors"
            )
            (stage / temporary_name).rename(stage / final_name)
            final_names.append(final_name)
        # Each retained key is already mapped to its temporary shard. Rewrite after final names are known.
        temp_to_final = {old: new for old, new in zip(output_shards, final_names)}
        for key, filename in list(final_weight_map.items()):
            final_weight_map[key] = temp_to_final[filename]

        config_path = stage / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        field_path = analysis["architecture"]["layer_config_field"].split(".")
        target: dict[str, Any] = config
        for field_name in field_path[:-1]:
            nested = target.get(field_name)
            if not isinstance(nested, dict):
                raise ValueError("The source model's layer-count config path is no longer valid.")
            target = nested
        count_field = field_path[-1]
        if count_field not in target:
            raise ValueError("The source model's layer-count field is missing from config.json.")
        target[count_field] = len(keep_layers)
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (stage / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_size}, "weight_map": final_weight_map},
                       ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest = {
            "schema_version": 1, "tool": "Forge Neural Playground",
            "source_model": str(source), "source_model_name": model_name or source.name,
            "original_layer_count": layer_count, "num_hidden_layers": len(keep_layers),
            "retained_layers": keep_layers, "removed_layers": sorted(set(range(layer_count)) - set(keep_layers)),
            "layer_prefix": analysis["layer_prefix"],
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "operation": "transformer_layer_pruning_and_reindexing",
            "validation_note": "Weights for retained blocks were copied byte-for-byte. Run model-load, perplexity, and task benchmark checks before deployment.",
        }
        (stage / "forge_neural_architecture.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(stage, destination)
        return {
            "model_path": str(destination), "model_name": model_name or destination.name,
            "original_layer_count": layer_count, "new_layer_count": len(keep_layers),
            "retained_layers": keep_layers, "removed_layers": manifest["removed_layers"],
            "total_parameters": analysis["total_parameters"],
            "approximate_removed_parameters": sum(
                layer["parameter_count"] for layer in analysis["layers"] if layer["index"] not in keep_map
            ),
            "weight_shards": len(final_names), "manifest": manifest,
        }
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

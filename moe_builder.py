"""Dense Llama/Mistral/Qwen2 to Mixtral-style MoE conversion with scoped diagnostics."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")
MLP_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")
SUPPORTED_MODEL_TYPES = {"llama", "mistral", "qwen2"}
DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8,
               "half": 2, "fp16": 2, "bf16": 2, "fp32": 4}


class MoEBuilderError(ValueError):
    """Raised when a checkpoint cannot safely be converted."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MoEBuilderError("Could not read " + path.name + ": " + str(exc)) from exc
    if not isinstance(value, dict):
        raise MoEBuilderError(path.name + " must contain a JSON object.")
    return value


def _weight_files(model_dir: Path) -> tuple[list[Path], dict[str, Any]]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = _read_json(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise MoEBuilderError("The safetensors index has no valid weight_map.")
        names = sorted({str(name) for name in weight_map.values()})
        files = [model_dir / name for name in names]
        missing = [name for name, path in zip(names, files) if not path.is_file()]
        if missing:
            raise MoEBuilderError("Missing checkpoint shard(s): " + ", ".join(missing[:4]))
        return files, index
    files = sorted(model_dir.glob("*.safetensors"))
    if files:
        return files, {}
    if list(model_dir.glob("*.bin")) or list(model_dir.glob("pytorch_model*.bin")):
        raise MoEBuilderError("This converter reads safetensors directly. A PyTorch .bin checkpoint may still be a valid Transformers model, but this MoE conversion path cannot safely repack it yet. Use a safetensors checkpoint for this operation.")
    raise MoEBuilderError("No Hugging Face safetensors checkpoint was found in this folder.")


def inspect_dense_model(model_dir: str | Path) -> dict[str, Any]:
    """Inspect a local Hugging Face checkpoint and explain conversion scope."""
    root = Path(model_dir).expanduser().resolve()
    if not root.is_dir():
        raise MoEBuilderError(
            "Forge could not find a complete local checkpoint. Download the model in Model Manager "
            "first, or enter its local checkpoint folder."
        )
    config = _read_json(root / "config.json")
    model_type = str(config.get("model_type") or "").lower()
    text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    dims = text_config if text_config and not config.get("hidden_size") else config
    hidden = dims.get("hidden_size", config.get("hidden_size"))
    intermediate = dims.get("intermediate_size", config.get("intermediate_size"))
    layers = dims.get("num_hidden_layers", config.get("num_hidden_layers"))
    reasons: list[str] = []

    if model_type not in SUPPORTED_MODEL_TYPES:
        if model_type == "muse_glimmer" or str(text_config.get("model_type") or "") == "muse_glimmer_text":
            reasons.append(
                "Muse Glimmer is a valid dense multimodal checkpoint, but this MoE Builder only emits "
                "standard Mixtral architecture. Muse Glimmer has its own multimodal wrapper, vision encoder, "
                "and hybrid-attention text decoder; rewriting its layers as Mixtral would discard required "
                "architecture behavior. This is a limitation of this conversion tool, not a Forge-wide model ban."
            )
        else:
            reasons.append(
                "This MoE Builder currently has no conversion adapter for the "
                + (model_type or "unknown")
                + " architecture. It converts standard dense Llama and Mistral checkpoints to Mixtral format. "
                "This does not determine whether the model can be used by Forge's other runtimes or workflows."
            )

    if model_type == "qwen2":
        if config.get("attention_bias") is True:
            reasons.append("This Qwen2 checkpoint enables attention projection biases, which the Mixtral target cannot preserve.")
        if config.get("mlp_bias") is True:
            reasons.append("This Qwen2 checkpoint enables MLP biases, which the Mixtral target cannot preserve.")
        if config.get("use_sliding_window") is True:
            reasons.append("This Qwen2 checkpoint enables sliding-window attention, which the Mixtral target cannot preserve.")
        heads = config.get("num_attention_heads")
        head_dim = config.get("head_dim")
        if isinstance(heads, int) and heads > 0 and isinstance(head_dim, int) and isinstance(hidden, int):
            if hidden % heads or head_dim != hidden // heads:
                reasons.append("This Qwen2 checkpoint uses a non-standard attention head dimension that the Mixtral target cannot preserve.")

    is_multimodal = bool(config.get("vision_config")) or bool(config.get("image_token_id"))
    if is_multimodal:
        reasons.append("This converter only preserves text-only Llama, Mistral, and standard Qwen2 checkpoints. It cannot preserve a vision encoder, projector, or multimodal wrapper.")

    if config.get("quantization_config"):
        reasons.append("Quantized checkpoints must be dequantized before this conversion.")
    if not all(isinstance(value, int) and value > 0 for value in (hidden, intermediate, layers)):
        reasons.append(
            "The model config does not expose hidden_size, intermediate_size, and num_hidden_layers "
            "at the top level or inside text_config."
        )
    try:
        shards, index = _weight_files(root)
    except MoEBuilderError as exc:
        shards, index = [], {}
        reasons.append(str(exc))
    dtype_name = str(
        config.get("torch_dtype") or config.get("dtype")
        or dims.get("torch_dtype") or "float16"
    ).lower().replace("torch.", "")
    dtype_bytes = DTYPE_BYTES.get(dtype_name, 2)
    if dtype_name == "bfloat16" and importlib.util.find_spec("torch") is None:
        reasons.append("This BF16 checkpoint requires PyTorch for tensor-safe conversion; install torch in the Forge environment.")
    total_bytes = sum(path.stat().st_size for path in shards)
    if len(shards) == 1 and index:
        total_bytes = int((index.get("metadata") or {}).get("total_size") or total_bytes)
    return {
        "supported": not reasons, "reason": " ".join(reasons), "model_path": str(root),
        "model_type": model_type,
        "text_model_type": str(text_config.get("model_type") or "") or None,
        "architectures": config.get("architectures") or [],
        "is_multimodal": bool(config.get("vision_config")) or bool(config.get("image_token_id")),
        "hidden_size": hidden if isinstance(hidden, int) else None,
        "intermediate_size": intermediate if isinstance(intermediate, int) else None,
        "num_hidden_layers": layers if isinstance(layers, int) else None,
        "torch_dtype": dtype_name, "weight_shards": len(shards),
        "weight_bytes": total_bytes,
        "estimated_parameters": int(total_bytes / dtype_bytes) if total_bytes else None,
    }

def make_moe_config(source_config: dict[str, Any], num_experts: int,
                    experts_per_token: int, strategy: str) -> dict[str, Any]:
    """Return a Mixtral-style model config for partitioned or replicated experts."""
    if strategy not in {"split", "replicate"}:
        raise MoEBuilderError("Choose split or replicate for expert initialization.")
    if num_experts < 2 or num_experts > 16:
        raise MoEBuilderError("Expert count must be between 2 and 16.")
    if experts_per_token < 1 or experts_per_token >= num_experts:
        raise MoEBuilderError("Experts per token must be at least 1 and lower than the expert count.")
    model_type = str(source_config.get("model_type") or "").lower()
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise MoEBuilderError(
            "This MoE Builder has no conversion adapter for " + (model_type or "unknown") +
            ". Forge may still support the model through another compatible runtime or workflow."
        )
    if model_type == "qwen2":
        if source_config.get("attention_bias") is True or source_config.get("mlp_bias") is True:
            raise MoEBuilderError("This Qwen2 checkpoint has attention or MLP biases that the Mixtral target cannot preserve.")
        if source_config.get("use_sliding_window") is True:
            raise MoEBuilderError("This Qwen2 checkpoint uses sliding-window attention that the Mixtral target cannot preserve.")
        heads = source_config.get("num_attention_heads")
        head_dim = source_config.get("head_dim")
        hidden = source_config.get("hidden_size")
        if isinstance(heads, int) and heads > 0 and isinstance(head_dim, int) and isinstance(hidden, int):
            if hidden % heads or head_dim != hidden // heads:
                raise MoEBuilderError("This Qwen2 checkpoint uses a non-standard attention head dimension.")
    result = dict(source_config)
    if model_type == "qwen2":
        result.pop("use_sliding_window", None)
        result.pop("max_window_layers", None)
        result.pop("sliding_window", None)
    result["model_type"] = "mixtral"
    result["architectures"] = ["MixtralForCausalLM"]
    result["num_local_experts"] = num_experts
    result["num_experts_per_tok"] = experts_per_token
    result["router_aux_loss_coef"] = float(result.get("router_aux_loss_coef") or 0.001)
    if strategy == "split":
        result["intermediate_size"] = int(math.ceil(int(source_config["intermediate_size"]) / num_experts))
    result.pop("auto_map", None)
    return result


def estimate_moe_size(inspection: dict[str, Any], num_experts: int,
                      experts_per_token: int, strategy: str) -> dict[str, int]:
    hidden = int(inspection["hidden_size"])
    intermediate = int(inspection["intermediate_size"])
    layers = int(inspection["num_hidden_layers"])
    dtype_bytes = DTYPE_BYTES.get(str(inspection.get("torch_dtype")), 2)
    source_bytes = int(inspection.get("weight_bytes") or 0)
    dense_ffn_bytes = 3 * hidden * intermediate * layers * dtype_bytes
    router_bytes = num_experts * hidden * layers * dtype_bytes
    if strategy == "replicate":
        output_bytes = source_bytes + dense_ffn_bytes * (num_experts - 1) + router_bytes
        expert_factor = num_experts
    else:
        padding = (num_experts * math.ceil(intermediate / num_experts) - intermediate)
        output_bytes = source_bytes + router_bytes + padding * 3 * hidden * layers * dtype_bytes
        expert_factor = 1
    source_params = int(source_bytes / dtype_bytes)
    ffn_params = 3 * hidden * intermediate * layers
    non_ffn_params = max(0, source_params - ffn_params)
    total_params = non_ffn_params + ffn_params * expert_factor + num_experts * hidden * layers
    active_params = non_ffn_params + ffn_params * experts_per_token * expert_factor / num_experts
    return {"estimated_output_bytes": int(output_bytes),
            "estimated_total_parameters": int(total_params),
            "estimated_active_parameters": int(active_params)}


def _ignore_weight_files(_directory: str, names: list[str]) -> set[str]:
    ignored = set()
    for name in names:
        lower = name.lower()
        if lower.endswith((".safetensors", ".bin", ".pt", ".pth")) or name in {"model.safetensors.index.json", "pytorch_model.bin.index.json"}:
            ignored.add(name)
    return ignored


def convert_dense_checkpoint(model_dir: str | Path, output_dir: str | Path,
                             num_experts: int = 8, experts_per_token: int = 2,
                             strategy: str = "split", seed: int = 42,
                             progress: Callable[[int, str], None] | None = None) -> dict[str, Any]:
    """Convert a local dense checkpoint; this initializes, but does not train, its experts."""
    dtype_config = _read_json(Path(model_dir).expanduser().resolve() / "config.json")
    dtype_name = str(dtype_config.get("torch_dtype") or dtype_config.get("dtype") or "float16").lower().replace("torch.", "")
    torch_mode = dtype_name == "bfloat16"
    if torch_mode:
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError as exc:
            raise MoEBuilderError("BF16 conversion requires PyTorch and safetensors.torch.") from exc
        from safetensors import safe_open
        torch_generator = torch.Generator(device="cpu").manual_seed(seed)
        def contiguous(value): return value.contiguous()
        def random_router(dtype, experts, width):
            return (torch.randn((experts, width), generator=torch_generator, dtype=dtype) * 0.02).contiguous()
        def clone_tensor(value): return value.clone()
        def split_tensor(value, axis, start, width, dtype):
            shape = list(value.shape); shape[axis] = width
            converted = torch.zeros(shape, dtype=dtype, device="cpu")
            end = min(start + width, intermediate)
            if end > start:
                if axis == 0: converted[:end - start, :] = value[start:end, :]
                else: converted[:, :end - start] = value[:, start:end]
            return converted.contiguous()
        def tensor_nbytes(value): return int(value.numel() * value.element_size())
        open_framework = "pt"
    else:
        import numpy as np
        from safetensors import safe_open
        from safetensors.numpy import save_file
        rng = np.random.default_rng(seed)
        def contiguous(value): return np.ascontiguousarray(value)
        def random_router(dtype, experts, width): return rng.normal(0.0, 0.02, size=(experts, width)).astype(dtype)
        def clone_tensor(value): return value.copy()
        def split_tensor(value, axis, start, width, dtype):
            shape = list(value.shape); shape[axis] = width
            converted = np.zeros(shape, dtype=dtype)
            end = min(start + width, intermediate)
            if end > start:
                if axis == 0: converted[:end - start, :] = value[start:end, :]
                else: converted[:, :end - start] = value[:, start:end]
            return np.ascontiguousarray(converted)
        def tensor_nbytes(value): return int(value.nbytes)
        open_framework = "numpy"

    source = Path(model_dir).expanduser().resolve()
    target = Path(output_dir).expanduser().resolve()
    inspection = inspect_dense_model(source)
    if not inspection["supported"]:
        raise MoEBuilderError(inspection["reason"])
    source_config = _read_json(source / "config.json")
    target_config = make_moe_config(source_config, num_experts, experts_per_token, strategy)
    estimates = estimate_moe_size(inspection, num_experts, experts_per_token, strategy)
    if target == source or source in target.parents:
        raise MoEBuilderError("The output folder cannot be the source model folder or a folder inside it.")
    if target.exists():
        raise MoEBuilderError("The output folder already exists. Choose a new output name.")
    target.parent.mkdir(parents=True, exist_ok=True)
    required_bytes = int(estimates["estimated_output_bytes"] * 1.12)
    if required_bytes > shutil.disk_usage(target.parent).free:
        raise MoEBuilderError("Not enough free disk space for the estimated output plus 12% headroom.")
    try:
        import psutil
        working_set = estimates["estimated_output_bytes"] / max(1, int(inspection["num_hidden_layers"]))
        if working_set > psutil.virtual_memory().available * 0.55:
            raise MoEBuilderError("The estimated per-layer conversion working set is too large for currently available memory. Use partition mode or a smaller checkpoint.")
    except ImportError:
        pass
    shards, _index = _weight_files(source)
    work = Path(tempfile.mkdtemp(prefix=target.name + ".building-", dir=str(target.parent)))
    try:
        shutil.copytree(source, work, dirs_exist_ok=True, ignore=_ignore_weight_files)
        (work / "config.json").write_text(
            json.dumps(target_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        hidden = int(source_config["hidden_size"])
        intermediate = int(source_config["intermediate_size"])
        layer_count = int(source_config["num_hidden_layers"])
        expert_width = int(target_config["intermediate_size"])
        weight_map: dict[str, str] = {}
        total_tensor_bytes = 0
        
        def save_shard(filename: str, tensors: dict[str, Any]) -> None:
            nonlocal total_tensor_bytes
            if not tensors:
                return
            save_file(tensors, str(work / filename), metadata={"format": "pt"})
            for key, tensor in tensors.items():
                weight_map[key] = filename
                total_tensor_bytes += tensor_nbytes(tensor)

        for layer_index in range(layer_count):
            layer_tensors: dict[str, Any] = {}
            converted_projections: set[str] = set()
            router_key = "model.layers." + str(layer_index) + ".block_sparse_moe.gate.weight"
            for shard_path in shards:
                with safe_open(str(shard_path), framework=open_framework, device="cpu") as handle:
                    for key in handle.keys():
                        layer_match = LAYER_RE.match(key)
                        if not layer_match or int(layer_match.group(1)) != layer_index:
                            continue
                        mlp_match = MLP_RE.match(key)
                        if mlp_match:
                            projection = mlp_match.group(2)
                            tensor = contiguous(handle.get_tensor(key))
                            if router_key not in layer_tensors:
                                router = random_router(tensor.dtype, num_experts, hidden)
                                layer_tensors[router_key] = contiguous(router)
                            for expert_index in range(num_experts):
                                prefix = ("model.layers." + str(layer_index) +
                                          ".block_sparse_moe.experts." + str(expert_index) + ".")
                                target_name = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}[projection]
                                if strategy == "replicate":
                                    converted = clone_tensor(tensor)
                                else:
                                    axis = 1 if projection == "down_proj" else 0
                                    start = expert_index * expert_width
                                    end = min(start + expert_width, intermediate)
                                    converted = split_tensor(tensor, axis, start, expert_width, tensor.dtype)
                                layer_tensors[prefix + target_name + ".weight"] = contiguous(converted)
                            converted_projections.add(projection)
                        else:
                            if ".mlp." in key:
                                raise MoEBuilderError("Unsupported dense FFN tensor " + key +
                                    ". Only standard bias-free Llama/Mistral FFNs are supported.")
                            layer_tensors[key] = contiguous(handle.get_tensor(key))
            if converted_projections != {"gate_proj", "up_proj", "down_proj"}:
                missing = sorted({"gate_proj", "up_proj", "down_proj"} - converted_projections)
                raise MoEBuilderError("Layer " + str(layer_index) + " is missing required dense FFN tensor(s): " +
                                      ", ".join(missing))
            filename = "model-layer-" + str(layer_index + 1).zfill(5) + ".safetensors"
            save_shard(filename, layer_tensors)
            if progress:
                progress(10 + int(75 * (layer_index + 1) / layer_count),
                         "Converted transformer layer " + str(layer_index + 1) + " of " + str(layer_count))

        # Preserve embeddings, final normalization, output head, and other non-layer tensors.
        for shard_index, shard_path in enumerate(shards, start=1):
            shared_tensors: dict[str, Any] = {}
            with safe_open(str(shard_path), framework=open_framework, device="cpu") as handle:
                for key in handle.keys():
                    if not LAYER_RE.match(key):
                        shared_tensors[key] = contiguous(handle.get_tensor(key))
            filename = "model-shared-" + str(shard_index).zfill(5) + ".safetensors"
            save_shard(filename, shared_tensors)

        if not weight_map:
            raise MoEBuilderError("No model tensors were converted.")
        index = {"metadata": {"total_size": total_tensor_bytes}, "weight_map": weight_map}
        (work / "model.safetensors.index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if progress:
            progress(95, "Writing model index and final configuration")
        os.replace(work, target)
        if progress:
            progress(100, "MoE checkpoint is ready")
        return {"output_path": str(target), "model_type": "mixtral", "strategy": strategy,
                "num_experts": num_experts, "experts_per_token": experts_per_token,
                "total_tensor_bytes": total_tensor_bytes, **estimates}
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise

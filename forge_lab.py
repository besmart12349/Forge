"""Forge Lab APIs: model registry, dataset analysis, experiments, storage, and custom benchmarks."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import server as forge
import moe_builder

router = APIRouter()
ACTIVE_STATES = {"queued", "running", "paused", "canceling"}
ANNOTATIONS = forge.DATA / "model-registry.json"
CUSTOM_BENCHMARKS = forge.DATA / "custom-benchmarks"
CUSTOM_BENCHMARKS.mkdir(parents=True, exist_ok=True)
MAX_PROFILE_ROWS = 50000
MAX_DEDUP_ROWS = 500000
MAX_MIX_ROWS = 200000


def _json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _annotations() -> dict[str, Any]:
    value = _json(ANNOTATIONS, {})
    return value if isinstance(value, dict) else {}


def _safe_key(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value or ""):
        raise HTTPException(400, "Invalid registry or resource identifier.")
    return value


def _dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def _annotation(entry_id: str) -> dict[str, Any]:
    return _annotations().get(entry_id, {})


def _entry(entry_id: str, kind: str, title: str, model: str, status: str,
           created_at: str, path: str | None, **extra: Any) -> dict[str, Any]:
    saved = _annotation(entry_id)
    return {
        "id": entry_id, "kind": kind, "title": saved.get("title") or title,
        "model": model, "status": status, "created_at": created_at,
        "path": path, "tags": saved.get("tags", []),
        "notes": saved.get("notes", ""), "favorite": bool(saved.get("favorite", False)),
        **extra,
    }


def _registry_entries() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for folder in forge.RUNS.iterdir():
        record = _json(folder / "run.json")
        if not isinstance(record, dict) or not record.get("id"):
            continue
        adapter = Path(str(record.get("adapter_path") or folder / "adapters"))
        entries.append(_entry(
            "run_" + str(record["id"]), "adapter", str(record.get("model") or "Trained adapter"),
            str(record.get("model") or ""), str(record.get("status") or "unknown"),
            str(record.get("created_at") or ""), str(adapter),
            run_id=record.get("id"), adapter_exists=adapter.exists(),
            adapter_bytes=_dir_size(adapter), dataset_ids=record.get("dataset_ids") or [record.get("dataset_id")],
            dataset_formats=record.get("dataset_formats", []), training_mode=record.get("training_mode"),
            fine_tune_type=record.get("fine_tune_type"), learning_rate=record.get("learning_rate"),
            iterations=record.get("iterations"), parent_run_id=record.get("resume_run_id"),
            trained_tokens=record.get("trained_tokens"), parameters=record.get("total_parameters"),
            compute_target=record.get("compute_target", "local"),
        ))
    for folder in forge.EXPORTS.iterdir():
        record = _json(folder / "export.json")
        if not isinstance(record, dict) or not record.get("id"):
            continue
        output = str(record.get("output") or "")
        entries.append(_entry(
            "export_" + str(record["id"]), "export", str(record.get("format") or "Model export"),
            str(record.get("model") or ""), str(record.get("status") or "unknown"),
            str(record.get("created_at") or ""), output,
            export_id=record.get("id"), format=record.get("format"),
            artifact_exists=bool(output and Path(output).exists()),
            group_size=record.get("ternary_group_size"),
            destination=record.get("repo_id") or record.get("destination_path"),
        ))
    try:
        cache_entries = forge.cache_model_details()
    except Exception:
        cache_entries = []
    for item in cache_entries:
        if not item.get("complete"):
            continue
        model_id = str(item.get("id") or "")
        key = "cache_" + hashlib.sha1(model_id.encode("utf-8")).hexdigest()[:16]
        entries.append(_entry(
            key, "base_model", model_id, model_id, "ready", "", str(item.get("path")),
            source=item.get("source"), size_bytes=item.get("size_bytes", 0),
            pinned=bool(item.get("pinned")),
        ))
    entries.sort(key=lambda x: (not x["favorite"], x["kind"], x["title"].lower(), x["created_at"]), reverse=False)
    return entries


def _find_entry(entry_id: str) -> dict[str, Any]:
    key = _safe_key(entry_id)
    found = next((item for item in _registry_entries() if item["id"] == key), None)
    if found is None:
        raise HTTPException(404, "Model registry entry not found.")
    return found


def _read_rows(dataset_id: str):
    folder = forge.DATASETS / forge.safe_id(dataset_id)
    path = folder / "train.jsonl"
    if not path.is_file() or not (folder / "dataset.json").is_file():
        raise HTTPException(404, "Dataset not found.")
    def iterator():
        with path.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise HTTPException(422, "Dataset contains invalid JSON at line " + str(index) + ".") from exc
                if not isinstance(row, dict):
                    raise HTTPException(422, "Dataset rows must be JSON objects.")
                yield row
    return folder, path, iterator()


def _row_text(row: dict[str, Any]) -> str:
    pieces: list[str] = []
    for key in ("text", "prompt", "completion", "user", "assistant", "question", "answer", "response"):
        value = row.get(key)
        if isinstance(value, str):
            pieces.append(value)
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            value = message.get("content") or message.get("text") or ""
            if isinstance(value, str):
                pieces.append(value)
            elif isinstance(value, list):
                for part in value:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        pieces.append(part["text"])
    return " ".join(pieces).strip()


def _fingerprint(row: dict[str, Any]) -> str:
    raw = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _profile(dataset_id: str, limit: int = MAX_PROFILE_ROWS) -> dict[str, Any]:
    folder, path, rows = _read_rows(dataset_id)
    meta = _json(folder / "dataset.json", {})
    seen: set[str] = set()
    duplicates = empty = short = reasoning = scanned = 0
    total_chars = 0
    field_counts: dict[str, int] = {}
    for row in rows:
        scanned += 1
        if scanned > limit:
            break
        digest = _fingerprint(row)
        if digest in seen:
            duplicates += 1
        else:
            seen.add(digest)
        for field in row:
            field_counts[field] = field_counts.get(field, 0) + 1
        text = _row_text(row)
        if not text:
            empty += 1
        elif len(text) < 24:
            short += 1
        total_chars += len(text)
        if "<think>" in text or "<thinking>" in text or any(
            field in row for field in ("reasoning_content", "reasoning", "analysis")
        ):
            reasoning += 1
    scanned = min(scanned, limit)
    total = int(meta.get("examples") or scanned)
    duplicate_rate = duplicates / max(1, scanned)
    empty_rate = empty / max(1, scanned)
    short_rate = short / max(1, scanned)
    score = max(0, min(100, round(100 - duplicate_rate * 35 - empty_rate * 45 - short_rate * 12)))
    return {
        "dataset": meta, "path_bytes": path.stat().st_size if path.exists() else 0,
        "total_examples": total, "scanned_examples": scanned, "sample_limited": total > scanned,
        "duplicate_rows": duplicates, "empty_rows": empty, "short_rows": short,
        "reasoning_rows": reasoning, "average_characters": round(total_chars / max(1, scanned), 1),
        "field_coverage": [{"field": key, "rows": value, "percent": round(100 * value / max(1, scanned), 1)}
                           for key, value in sorted(field_counts.items(), key=lambda pair: (-pair[1], pair[0]))],
        "quality_score": score,
        "quality_method": "Heuristic from sampled exact duplicates, empty examples, and very short text. It is a data hygiene indicator, not a model-quality score.",
    }


class RegistryUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    tags: list[str] | None = Field(default=None, max_length=20)
    notes: str | None = Field(default=None, max_length=5000)
    favorite: bool | None = None


class DatasetMixItem(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=80)
    weight: float = Field(default=1.0, gt=0, le=100)


class DatasetMixRequest(BaseModel):
    items: list[DatasetMixItem] = Field(min_length=2, max_length=8)
    training_mode: str = "sft"
    rows: int | None = Field(default=None, ge=1, le=MAX_MIX_ROWS)
    seed: int = Field(default=42, ge=0, le=2147483647)
    name: str = Field(default="Weighted dataset mix", min_length=1, max_length=120)


class CustomBenchmarkItem(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    expected: str = Field(min_length=1, max_length=2000)


class CustomBenchmarkCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=1000)
    items: list[CustomBenchmarkItem] = Field(min_length=1, max_length=500)


class CustomBenchmarkRun(BaseModel):
    model: str = Field(min_length=2, max_length=240)
    runtime: str = "mlx"
    adapter_path: str | None = None
    endpoint: str | None = None
    api_key: str | None = Field(default=None, max_length=500)
    max_tokens: int = Field(default=512, ge=16, le=8192)


@router.get("/api/lab/registry")
def model_registry() -> dict[str, Any]:
    entries = _registry_entries()
    return {"models": entries, "count": len(entries),
            "adapter_count": sum(1 for item in entries if item["kind"] == "adapter"),
            "export_count": sum(1 for item in entries if item["kind"] == "export")}


@router.patch("/api/lab/registry/{entry_id}")
def update_registry_entry(entry_id: str, body: RegistryUpdate) -> dict[str, Any]:
    current = _find_entry(entry_id)
    patch = body.model_dump(exclude_unset=True)
    if "title" in patch and patch["title"] is not None:
        patch["title"] = patch["title"].strip()[:120] or current["model"] or current["title"]
    if "tags" in patch and patch["tags"] is not None:
        patch["tags"] = list(dict.fromkeys(tag.strip()[:32] for tag in patch["tags"] if tag.strip()))[:20]
    saved = _annotations()
    merged = dict(saved.get(entry_id, {}))
    merged.update(patch)
    saved[entry_id] = merged
    _atomic_json(ANNOTATIONS, saved)
    return next(item for item in _registry_entries() if item["id"] == entry_id)


@router.patch("/api/lab/experiments/{experiment_id}")
def annotate_experiment(experiment_id: str, body: RegistryUpdate) -> dict[str, Any]:
    kind, separator, raw_id = experiment_id.partition("_")
    if not separator or kind not in {"run", "evaluation", "export"}:
        raise HTTPException(400, "Use a run_, evaluation_, or export_ experiment identifier.")
    key_id = forge.safe_id(raw_id)
    jobs = forge.jobs()["jobs"]
    job = next((item for item in jobs if str(item.get("id")) == key_id), None)
    if job is None:
        raise HTTPException(404, "Experiment not found.")
    key = kind + "_" + key_id
    patch = body.model_dump(exclude_unset=True)
    if "title" in patch and patch["title"] is not None:
        patch["title"] = patch["title"].strip()[:120]
    if "tags" in patch and patch["tags"] is not None:
        patch["tags"] = list(dict.fromkeys(tag.strip()[:32] for tag in patch["tags"] if tag.strip()))[:20]
    saved = _annotations()
    merged = dict(saved.get(key, {}))
    merged.update(patch)
    saved[key] = merged
    _atomic_json(ANNOTATIONS, saved)
    return {"id": key, "annotation": merged}


@router.get("/api/lab/registry/{entry_id}/architecture")
def model_architecture(entry_id: str) -> dict[str, Any]:
    entry = _find_entry(entry_id)
    model_id = entry.get("model") or ""
    if entry["kind"] == "adapter":
        record = _json(forge.RUNS / str(entry.get("run_id")) / "run.json", {})
        model_id = record.get("model") or model_id
    model_path = None
    try:
        model_path = forge._resolve_cached_model_path(str(model_id))
    except Exception:
        model_path = None
    if not model_path:
        candidate = Path(str(model_id)).expanduser()
        if candidate.is_dir():
            model_path = candidate
    if not model_path:
        raise HTTPException(404, "The base model config is not cached locally. Download the model to inspect its architecture.")
    config_path = Path(model_path) / "config.json"
    config = _json(config_path)
    if not isinstance(config, dict):
        raise HTTPException(404, "No readable config.json was found for this model.")
    keys = (
        "model_type", "architectures", "hidden_size", "intermediate_size",
        "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "head_dim", "max_position_embeddings", "vocab_size", "torch_dtype",
        "tie_word_embeddings", "sliding_window", "vision_config", "text_config",
        "quantization_config",
    )
    return {"entry": entry, "config_path": str(config_path),
            "architecture": {key: config[key] for key in keys if key in config}}


@router.get("/api/lab/compare-models")
def compare_model_entries(a: str, b: str) -> dict[str, Any]:
    first, second = _find_entry(a), _find_entry(b)
    keys = ("kind", "model", "status", "format", "training_mode", "fine_tune_type",
            "learning_rate", "iterations", "parameters", "trained_tokens", "compute_target")
    differences = []
    for key in keys:
        left, right = first.get(key), second.get(key)
        if left != right:
            differences.append({"field": key.replace("_", " ").title(), "a": left, "b": right})
    return {"a": first, "b": second, "differences": differences}


@router.get("/api/lab/registry/{entry_id}/checkpoints")
def model_checkpoints(entry_id: str) -> dict[str, Any]:
    entry = _find_entry(entry_id)
    if entry["kind"] != "adapter":
        return {"checkpoints": [], "message": "Only training adapters have checkpoints."}
    run_id = forge.safe_id(str(entry.get("run_id") or ""))
    run_dir = (forge.RUNS / run_id).resolve()
    adapter_dir = (run_dir / "adapters").resolve()
    if run_dir not in adapter_dir.parents or not adapter_dir.is_dir():
        return {"checkpoints": [], "message": "No adapter checkpoint directory exists."}
    items = []
    for path in sorted(adapter_dir.rglob("*")):
        try:
            if path.is_file() and not path.is_symlink():
                items.append({"name": str(path.relative_to(adapter_dir)), "bytes": path.stat().st_size})
        except OSError:
            continue
    return {"checkpoints": items, "total_bytes": sum(item["bytes"] for item in items)}


@router.get("/api/lab/registry/{entry_id}/lineage")
def model_lineage(entry_id: str) -> dict[str, Any]:
    entry = _find_entry(entry_id)
    if entry["kind"] != "adapter":
        return {"entry": entry, "lineage": [], "message": "This entry is not a training adapter."}
    folder = forge.RUNS / str(entry.get("run_id"))
    record = _json(folder / "run.json", {})
    dataset_ids = record.get("dataset_ids") or ([record.get("dataset_id")] if record.get("dataset_id") else [])
    datasets = []
    for dataset_id in dataset_ids:
        data = _json(forge.DATASETS / str(dataset_id) / "dataset.json", {})
        datasets.append({"id": dataset_id, "name": data.get("name", str(dataset_id)),
                         "examples": data.get("examples"), "format": data.get("format")})
    parent = record.get("resume_run_id")
    return {
        "entry": entry, "base_model": record.get("model"), "datasets": datasets,
        "training": {key: record.get(key) for key in (
            "training_mode", "fine_tune_type", "learning_rate", "batch_size", "iterations",
            "max_seq_length", "seed", "reasoning_emphasis", "compute_target"
        ) if key in record},
        "parent_run_id": parent,
        "parent_entry_id": "run_" + str(parent) if parent else None,
        "created_at": record.get("created_at"), "adapter_path": record.get("adapter_path"),
    }


@router.get("/api/lab/registry/{entry_id}/card")
def model_card(entry_id: str) -> dict[str, Any]:
    entry = _find_entry(entry_id)
    lineage = model_lineage(entry_id)
    lines = [
        "# " + str(entry.get("title") or entry.get("model") or "Forge model"),
        "", "Generated by Forge. Review and edit this card before publishing.",
        "", "## Model details", "- Type: " + str(entry.get("kind")),
        "- Base model: " + str(entry.get("model") or "Not recorded"),
        "- Status: " + str(entry.get("status")),
        "- Created: " + str(entry.get("created_at") or "Not recorded"),
    ]
    if entry.get("tags"):
        lines.extend(["- Tags: " + ", ".join(entry["tags"])])
    if lineage.get("datasets"):
        lines.extend(["", "## Training data"])
        lines.extend("- " + str(item["name"]) + " (" + str(item.get("examples") or "?") + " examples; " + str(item.get("format") or "unknown") + ")"
                     for item in lineage["datasets"])
    if lineage.get("training"):
        lines.extend(["", "## Training configuration"])
        lines.extend("- " + key.replace("_", " ").title() + ": " + str(value)
                     for key, value in lineage["training"].items())
    if lineage.get("parent_run_id"):
        lines.extend(["", "Continued from run: " + str(lineage["parent_run_id"])])
    if entry.get("notes"):
        lines.extend(["", "## Notes", str(entry["notes"])])
    lines.extend(["", "## Limitations", "Training configuration and lineage are recorded metadata. Validate model behavior and benchmark performance independently before deployment."])
    return {"entry": entry, "markdown": "\n".join(lines) + "\n", "lineage": lineage}


@router.get("/api/lab/datasets/{dataset_id}/profile")
def dataset_profile(dataset_id: str) -> dict[str, Any]:
    return _profile(dataset_id)


@router.get("/api/lab/datasets/diff")
def dataset_diff(a: str, b: str) -> dict[str, Any]:
    a_folder, _, a_rows = _read_rows(a)
    b_folder, _, b_rows = _read_rows(b)
    a_meta, b_meta = _json(a_folder / "dataset.json", {}), _json(b_folder / "dataset.json", {})
    if a_meta.get("format") != b_meta.get("format"):
        return {"compatible": False, "message": "The datasets use different row schemas.",
                "a": a_meta, "b": b_meta, "shared_examples_sampled": 0}
    limit = 25000
    hashes_a: set[str] = set()
    hashes_b: set[str] = set()
    for index, row in enumerate(a_rows):
        if index >= limit:
            break
        hashes_a.add(_fingerprint(row))
    for index, row in enumerate(b_rows):
        if index >= limit:
            break
        hashes_b.add(_fingerprint(row))
    shared = len(hashes_a & hashes_b)
    denominator = max(1, len(hashes_a | hashes_b))
    return {
        "compatible": True, "a": a_meta, "b": b_meta,
        "a_sampled": len(hashes_a), "b_sampled": len(hashes_b),
        "shared_examples_sampled": shared,
        "jaccard_similarity_percent": round(100 * shared / denominator, 2),
        "sample_limit": limit,
    }


@router.post("/api/lab/datasets/{dataset_id}/deduplicate")
def deduplicate_dataset(dataset_id: str) -> dict[str, Any]:
    source, source_file, _ = _read_rows(dataset_id)
    meta = _json(source / "dataset.json", {})
    total = int(meta.get("examples") or 0)
    if total > MAX_DEDUP_ROWS:
        raise HTTPException(413, "Deduplication is capped at " + str(MAX_DEDUP_ROWS) + " rows to keep memory use predictable.")
    dataset_id_new = uuid.uuid4().hex[:12]
    destination = forge.DATASETS / dataset_id_new
    shutil.copytree(source, destination)
    output = destination / "train.jsonl"
    temp = destination / "train.jsonl.tmp"
    seen: set[str] = set()
    kept = removed = 0
    try:
        with source_file.open("r", encoding="utf-8") as input_handle, temp.open("w", encoding="utf-8") as output_handle:
            for line in input_handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                digest = _fingerprint(row)
                if digest in seen:
                    removed += 1
                    continue
                seen.add(digest)
                output_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
        temp.replace(output)
        new_meta = dict(meta)
        new_meta.update({"id": dataset_id_new, "name": "Deduplicated · " + str(meta.get("name") or dataset_id),
                         "examples": kept, "bytes": output.stat().st_size, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                         "deduplicated_from": dataset_id, "duplicates_removed": removed})
        _atomic_json(destination / "dataset.json", new_meta)
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        temp.unlink(missing_ok=True)
        raise
    return {"dataset": new_meta, "removed": removed, "kept": kept}


@router.post("/api/lab/datasets/mix")
def create_weighted_mix(body: DatasetMixRequest) -> dict[str, Any]:
    if body.training_mode not in {"sft", "cpt"}:
        raise HTTPException(400, "Choose SFT or CPT for the dataset mix.")
    source_items: list[tuple[Path, dict[str, Any], float]] = []
    for item in body.items:
        folder = forge.DATASETS / forge.safe_id(item.dataset_id)
        meta = _json(folder / "dataset.json")
        if not isinstance(meta, dict) or not (folder / "train.jsonl").is_file():
            raise HTTPException(404, "Dataset not found: " + item.dataset_id)
        source_items.append((folder, meta, item.weight))
    formats = {meta.get("format") for _, meta, _ in source_items}
    if len(formats) > 1 and body.training_mode != "cpt":
        raise HTTPException(400, "SFT mixtures require the same row schema. Use CPT to combine different text-compatible schemas.")
    if any(int(meta.get("vision_rows") or 0) for _, meta, _ in source_items):
        raise HTTPException(400, "The dataset mixer currently supports text-only datasets. Keep vision bundles separate so their image assets remain correctly linked.")
    total_available = sum(int(meta.get("examples") or 0) for _, meta, _ in source_items)
    row_count = min(body.rows or total_available, MAX_MIX_ROWS)
    if total_available <= 0 or row_count <= 0:
        raise HTTPException(400, "The selected datasets contain no examples.")
    files = [ (folder / "train.jsonl").open("r", encoding="utf-8") for folder, _, _ in source_items ]
    weights = [item[2] for item in source_items]
    current = [0.0] * len(weights)
    tie_order = list(range(len(weights)))
    random.Random(body.seed).shuffle(tie_order)
    tie_rank = {source_index: rank for rank, source_index in enumerate(tie_order)}
    weight_total = sum(weights)
    new_id = uuid.uuid4().hex[:12]
    folder = forge.DATASETS / new_id
    folder.mkdir(parents=True)
    written = 0
    try:
        with (folder / "train.jsonl").open("w", encoding="utf-8") as out:
            for index in range(row_count):
                for i, weight in enumerate(weights):
                    current[i] += weight
                chosen = max(range(len(weights)), key=lambda i: (current[i], -tie_rank[i]))
                current[chosen] -= weight_total
                line = files[chosen].readline()
                if not line:
                    files[chosen].close()
                    files[chosen] = (source_items[chosen][0] / "train.jsonl").open("r", encoding="utf-8")
                    line = files[chosen].readline()
                if not line:
                    raise ValueError("A selected source dataset is empty.")
                row = json.loads(line)
                if body.training_mode == "cpt":
                    row = {"text": forge.row_to_cpt_text(row, index + 1)}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
        output = folder / "train.jsonl"
        record = {
            "id": new_id, "name": body.name.strip(), "file_format": "MIX",
            "examples": written, "format": "text" if body.training_mode == "cpt" else next(iter(formats)),
            "fields": ["text"] if body.training_mode == "cpt" else _json(source_items[0][0] / "dataset.json", {}).get("fields", []),
            "bytes": output.stat().st_size, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mix_sources": [{"id": meta.get("id"), "name": meta.get("name"), "weight": weight}
                            for _, meta, weight in source_items],
            "mix_seed": body.seed, "mix_training_mode": body.training_mode,
            "mix_method": "Smooth weighted round-robin; exhausted sources cycle, so lower-weight sources may repeat rows.",
        }
        _atomic_json(folder / "dataset.json", record)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        for handle in files:
            try:
                handle.close()
            except Exception:
                pass
    return {"dataset": record}


@router.get("/api/lab/experiments")
def experiment_history() -> dict[str, Any]:
    jobs = forge.jobs()["jobs"]
    result = []
    annotations = _annotations()
    for job in jobs:
        if job.get("kind") not in {"training", "evaluation", "export"}:
            continue
        key = str(job.get("kind") or "job") + "_" + str(job.get("id") or "")
        saved = annotations.get(key, {})
        result.append({**job, "annotation": saved})
    return {"experiments": result}


@router.get("/api/lab/leaderboard")
def evaluation_leaderboard(benchmark: str | None = None) -> dict[str, Any]:
    records = forge.jobs()["jobs"]
    entries = []
    for job in records:
        if job.get("kind") != "evaluation" or job.get("status") != "completed":
            continue
        key = job.get("benchmark") or ""
        if benchmark and key != benchmark:
            continue
        result = job.get("results") or job
        score = result.get("score")
        if score is None:
            continue
        entries.append({
            "id": job.get("id"), "benchmark": key, "model": job.get("model"),
            "runtime": job.get("runtime"), "score": score,
            "metric": result.get("metric") or job.get("metric"),
            "correct": result.get("correct"), "total": result.get("scored_total") or result.get("total"),
            "samples": result.get("requested_samples"), "coverage_rate": result.get("coverage_rate"),
            "ci95_low": result.get("ci95_low"), "ci95_high": result.get("ci95_high"),
            "reasoning_effort": result.get("reasoning_effort"), "max_new_tokens": result.get("max_new_tokens"),
            "prompt_version": result.get("prompt_version"),
            "created_at": job.get("created_at") or job.get("started_at"),
            "adapter_path": job.get("adapter_path"),
        })
    # Runs of the same benchmark are ranked only against runs of the same sample size and
    # decoding setup: larger samples first, then score. A 25-item run cannot outrank a 500-item one.
    entries.sort(key=lambda item: (str(item["benchmark"]), -int(item["samples"] or 0), str(item["reasoning_effort"] or ""), -float(item["score"])))
    return {"entries": entries, "benchmarks": sorted({str(item["benchmark"]) for item in entries})}


@router.delete("/api/lab/evaluations/{evaluation_id}")
def delete_evaluation(evaluation_id: str) -> dict[str, str]:
    key = forge.safe_id(evaluation_id)
    folder = forge.EVALUATIONS / key
    record = _json(folder / "evaluation.json")
    if not isinstance(record, dict):
        raise HTTPException(404, "Evaluation not found.")
    with forge.LOCK:
        job = forge.JOBS.get(key)
        if job and job.get("status") in ACTIVE_STATES:
            raise HTTPException(409, "Stop or finish this evaluation before deleting it.")
    shutil.rmtree(folder)
    with forge.LOCK:
        forge.JOBS.pop(key, None)
        forge.PROCESSES.pop(key, None)
    return {"deleted": key}


@router.get("/api/lab/storage")
def storage_report() -> dict[str, Any]:
    groups = [
        ("datasets", forge.DATASETS), ("training runs", forge.RUNS),
        ("evaluations", forge.EVALUATIONS), ("exports", forge.EXPORTS),
        ("local exported models", forge.MODELS), ("custom benchmarks", CUSTOM_BENCHMARKS),
    ]
    details = []
    for name, path in groups:
        size = _dir_size(path)
        files = sum(1 for item in path.rglob("*") if item.is_file()) if path.exists() else 0
        details.append({"name": name, "path": str(path), "bytes": size, "files": files})
    try:
        disk = shutil.disk_usage(forge.DATA)
        free = disk.free
        total = disk.total
    except OSError:
        free = total = None
    return {"data_path": str(forge.DATA), "groups": details,
            "total_bytes": sum(item["bytes"] for item in details),
            "disk_free_bytes": free, "disk_total_bytes": total}


@router.get("/api/lab/diagnostics")
def diagnostics() -> dict[str, Any]:
    packages = {}
    for name in ("mlx", "mlx_lm", "datasets", "pyarrow", "transformers", "torch", "safetensors", "psutil", "fastapi", "uvicorn"):
        try:
            packages[name] = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            packages[name] = False
    try:
        disk = shutil.disk_usage(forge.DATA)
        disk_free = disk.free
    except OSError:
        disk_free = None
    try:
        memory = __import__("psutil").virtual_memory()
        memory_info = {"total": memory.total, "available": memory.available, "percent": memory.percent}
    except Exception:
        memory_info = {}
    return {
        "forge_version": forge.FORGE_VERSION, "python": sys.version.split()[0],
        "platform": platform.platform(), "machine": platform.machine(),
        "packages": packages, "memory": memory_info, "disk_free_bytes": disk_free,
        "data_path": str(forge.DATA),
    }


@router.get("/api/lab/quantization")
def quantization_reports() -> dict[str, Any]:
    reports = []
    for folder in forge.EXPORTS.iterdir():
        record = _json(folder / "export.json", {})
        if record.get("format") != "ternary" or record.get("status") != "completed":
            continue
        output = Path(str(record.get("output") or "")).expanduser()
        manifest_path = output / "forge_ternary.json"
        manifest = _json(manifest_path)
        if not isinstance(manifest, dict):
            continue
        quality = manifest.get("quality") or {}
        config = _json(output / "config.json", {})
        config_info = config.get("forge_ternary") or {}
        reports.append({
            "id": record.get("id"), "model": record.get("model"),
            "output": str(output), "created_at": record.get("created_at"),
            "format": manifest.get("format"), "group_size": manifest.get("group_size") or config_info.get("group_size") or record.get("ternary_group_size"),
            "threshold_mode": manifest.get("threshold_mode") or record.get("ternary_threshold_mode"),
            "artifact_bytes": manifest.get("artifact_bytes"), "original_weight_bytes": manifest.get("original_weight_bytes"),
            "output_weight_bytes": manifest.get("output_weight_bytes"),
            "savings_percent": manifest.get("weight_file_savings_percent"),
            "relative_rmse": quality.get("relative_rmse"), "cosine_similarity": quality.get("cosine_similarity"),
            "zero_fraction": quality.get("zero_fraction"), "tensor_count": len(manifest.get("tensor_map") or {}),
            "tensor_preview": [{"name": name, "shape": item.get("shape"), "dtype": item.get("dtype")}
                               for name, item in list((manifest.get("tensor_map") or {}).items())[:50] if isinstance(item, dict)],
            "compatibility": "Forge-specific storage artifact; stock MLX-LM and Transformers cannot load it directly.",
        })
    return {"reports": reports}


@router.get("/api/lab/custom-benchmarks")
def list_custom_benchmarks() -> dict[str, Any]:
    items = []
    for path in sorted(CUSTOM_BENCHMARKS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        record = _json(path)
        if isinstance(record, dict):
            items.append({key: record.get(key) for key in ("id", "name", "description", "created_at", "item_count")})
    return {"benchmarks": items}


@router.post("/api/lab/custom-benchmarks")
def create_custom_benchmark(body: CustomBenchmarkCreate) -> dict[str, Any]:
    benchmark_id = uuid.uuid4().hex[:12]
    record = {
        "id": benchmark_id, "name": body.name.strip(), "description": body.description.strip(),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "item_count": len(body.items), "items": [item.model_dump() for item in body.items],
        "scoring": "Case-insensitive exact match after whitespace normalization.",
    }
    _atomic_json(CUSTOM_BENCHMARKS / (benchmark_id + ".json"), record)
    return {key: value for key, value in record.items() if key != "items"}


@router.delete("/api/lab/custom-benchmarks/{benchmark_id}")
def delete_custom_benchmark(benchmark_id: str) -> dict[str, str]:
    key = _safe_key(benchmark_id)
    path = CUSTOM_BENCHMARKS / (key + ".json")
    if not path.is_file():
        raise HTTPException(404, "Custom benchmark not found.")
    path.unlink()
    return {"deleted": key}


def _normalize_answer(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _run_custom_benchmark(job_id: str, record: dict[str, Any], request: CustomBenchmarkRun) -> None:
    folder = forge.EVALUATIONS / job_id
    prediction_path = folder / "predictions.jsonl"
    correct = 0
    total = len(record["items"])
    try:
        with prediction_path.open("w", encoding="utf-8") as output:
            for index, item in enumerate(record["items"], 1):
                chat_request = forge.ChatRequest(
                    model=request.model, message=item["prompt"],
                    system="Answer the user prompt. Return only the answer, without an explanation.",
                    adapter_path=request.adapter_path, runtime=request.runtime,
                    endpoint=request.endpoint, api_key=request.api_key,
                    max_tokens=request.max_tokens, temperature=0.0, top_p=1.0,
                    repetition_penalty=1.0, reasoning_effort="auto",
                )
                result = forge.chat(chat_request)
                prediction = str(result.get("answer") or result.get("response") or "")
                is_correct = _normalize_answer(prediction) == _normalize_answer(item["expected"])
                correct += int(is_correct)
                row = {"index": index - 1, "prompt": item["prompt"], "expected": item["expected"],
                       "prediction": prediction, "correct": is_correct}
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                with forge.LOCK:
                    job = forge.JOBS.get(job_id)
                    if job:
                        job.update({"status": "running", "step": index,
                                    "progress": round(index * 100 / max(1, total)),
                                    "current_stage": "Evaluated " + str(index) + " / " + str(total)})
                        job.setdefault("logs", []).append({"time": forge.now(), "text": "Evaluated custom benchmark item " + str(index) + "/" + str(total)})
                        job["logs"] = job["logs"][-200:]
                current = _json(folder / "evaluation.json", {})
                current.update({"status": "running", "step": index, "progress": round(index * 100 / max(1, total))})
                _atomic_json(folder / "evaluation.json", current)
        score = round(100 * correct / max(1, total), 2)
        end_record = _json(folder / "evaluation.json", {})
        end_record.update({"status": "completed", "progress": 100, "step": total,
                           "correct": correct, "total": total, "scored_total": total,
                           "score": score, "metric": "Exact match accuracy (%)",
                           "ended_at": forge.now(), "results": {"score": score, "correct": correct, "total": total,
                           "scored_total": total, "metric": "Exact match accuracy (%)"}})
        _atomic_json(folder / "evaluation.json", end_record)
        with forge.LOCK:
            if job_id in forge.JOBS:
                forge.JOBS[job_id].update(end_record)
    except Exception as exc:
        failed = _json(folder / "evaluation.json", {})
        failed.update({"status": "failed", "error": str(exc), "ended_at": forge.now()})
        _atomic_json(folder / "evaluation.json", failed)
        with forge.LOCK:
            if job_id in forge.JOBS:
                forge.JOBS[job_id].update({"status": "failed", "error": str(exc), "ended_at": forge.now()})


@router.post("/api/lab/custom-benchmarks/{benchmark_id}/run")
def run_custom_benchmark(benchmark_id: str, body: CustomBenchmarkRun) -> dict[str, Any]:
    key = _safe_key(benchmark_id)
    record = _json(CUSTOM_BENCHMARKS / (key + ".json"))
    if not isinstance(record, dict):
        raise HTTPException(404, "Custom benchmark not found.")
    if body.runtime not in forge.ENGINES:
        raise HTTPException(400, "Choose a supported inference runtime.")
    if body.runtime in forge.REMOTE_ENGINES:
        try:
            forge.validate_endpoint(body.endpoint or forge.DEFAULT_OLLAMA)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if body.runtime == "openai_compatible" and not body.endpoint:
            raise HTTPException(400, "Configure an OpenAI-compatible endpoint first.")
    else:
        forge._local_ready(body.runtime)
        forge._local_adapter(body.adapter_path, body.runtime)
    job_id = uuid.uuid4().hex[:12]
    folder = forge.EVALUATIONS / job_id
    folder.mkdir(parents=True)
    job = {
        "id": job_id, "kind": "evaluation", "benchmark": "custom",
        "custom_benchmark_id": key, "custom_benchmark_name": record["name"],
        "model": body.model, "runtime": body.runtime, "adapter_path": body.adapter_path,
        "max_samples": len(record["items"]), "status": "queued", "progress": 0, "step": 0,
        "iterations": len(record["items"]), "created_at": forge.now(), "logs": [],
    }
    _atomic_json(folder / "evaluation.json", job)
    with forge.LOCK:
        forge.JOBS[job_id] = dict(job)
    thread = threading.Thread(target=_run_custom_benchmark, args=(job_id, record, body),
                              name="forge-custom-benchmark-" + job_id, daemon=True)
    thread.start()
    return {"id": job_id, "status": "queued", "benchmark": record["name"], "items": len(record["items"])}


# Local dense-to-MoE conversion builder and one-click workflow.
MOE_BUILDS = forge.DATA / "moe-builds"
MOE_BUILDS.mkdir(parents=True, exist_ok=True)


class MoEInspectRequest(BaseModel):
    model: str = Field(min_length=1, max_length=1000)


class MoEBuildRequest(BaseModel):
    source_type: str = "base_model"
    model: str | None = Field(default=None, max_length=1000)
    training_run_id: str | None = Field(default=None, max_length=80)
    output_name: str = Field(default="moe-model", min_length=1, max_length=80)
    num_experts: int = Field(default=8, ge=2, le=16)
    experts_per_token: int = Field(default=2, ge=1, le=15)
    strategy: str = "split"
    seed: int = Field(default=42, ge=0, le=2147483647)


def _moe_run_record(run_id: str) -> tuple[Path, dict[str, Any], Path]:
    key = forge.safe_id(run_id)
    run_dir = (forge.RUNS / key).resolve()
    record_path = run_dir / "run.json"
    record = _json(record_path)
    if not isinstance(record, dict) or str(record.get("id") or "") != key:
        raise HTTPException(404, "The selected training run was not found.")
    if record.get("status") != "completed":
        raise HTTPException(409, "MoE Builder can only use a successful, completed training run.")
    if record.get("compute_target", "local") != "local":
        raise HTTPException(400, "This run used remote CUDA/PEFT training. The current MoE pipeline can fuse local MLX adapters only.")
    adapter = Path(str(record.get("adapter_path") or (run_dir / "adapters"))).expanduser().resolve()
    if not adapter.is_relative_to(run_dir) or not (adapter / "adapters.safetensors").is_file():
        raise HTTPException(400, "The completed run does not contain a local MLX adapters.safetensors file to merge.")
    return run_dir, record, adapter


def _moe_job_path(job_id: str) -> Path:
    return MOE_BUILDS / (forge.safe_id(job_id) + ".json")


def _save_moe_job(record: dict[str, Any]) -> None:
    _atomic_json(_moe_job_path(str(record["id"])), record)


def _moe_read_model_config(model: str) -> tuple[Path | None, dict[str, Any]]:
    candidate = Path(model).expanduser()
    if candidate.is_dir():
        config_path = candidate.resolve() / "config.json"
        config = _json(config_path)
        if not isinstance(config, dict):
            raise moe_builder.MoEBuilderError("The selected local folder does not contain a readable config.json.")
        return candidate.resolve(), config

    try:
        cached = forge._resolve_cached_model_path(model)
    except Exception:
        cached = None
    if cached and Path(cached).is_dir():
        config = _json(Path(cached) / "config.json")
        if not isinstance(config, dict):
            raise moe_builder.MoEBuilderError("The cached model is missing a readable config.json.")
        return Path(cached).resolve(), config

    if not forge.MODEL_ID_RE.fullmatch(model or ""):
        raise moe_builder.MoEBuilderError("Enter a local checkpoint folder or a Hugging Face model ID in account/model format.")

    try:
        from huggingface_hub import hf_hub_download
        config_file = Path(hf_hub_download(repo_id=model, filename="config.json"))
    except Exception as exc:
        raise moe_builder.MoEBuilderError("Could not read the model's small config.json from Hugging Face: " + str(exc)[:350]) from exc
    config = _json(config_file)
    if not isinstance(config, dict):
        raise moe_builder.MoEBuilderError("The Hugging Face repository did not provide a readable config.json.")
    return None, config


def _moe_validate_architecture(config: dict[str, Any], options: dict[str, Any]) -> None:
    model_type = str(config.get("model_type") or "").lower()
    if model_type == "muse_glimmer":
        raise moe_builder.MoEBuilderError(
            "Muse Glimmer 1.5 was identified, but no architecture-preserving Muse Glimmer MoE adapter exists yet. "
            "Its dedicated perception encoder and local/global hybrid-attention text stack cannot be rewritten as Mixtral "
            "without losing required behavior. Forge stopped after checking config.json; it did not download the full checkpoint."
        )
    if model_type not in moe_builder.SUPPORTED_MODEL_TYPES:
        raise moe_builder.MoEBuilderError(
            "No MoE conversion adapter exists for " + (model_type or "unknown") +
            ". Current adapters are standard text-only Llama, Mistral, and guarded Qwen2. This does not block other Forge workflows."
        )
    if config.get("vision_config") or config.get("image_token_id"):
        raise moe_builder.MoEBuilderError(
            "This model is multimodal. The current MoE converter only preserves text-only transformer checkpoints; "
            "it does not rewrite vision encoders, projectors, or multimodal wrappers."
        )
    if config.get("quantization_config"):
        raise moe_builder.MoEBuilderError("The MoE conversion path requires unquantized safetensors weights.")
    try:
        moe_builder.make_moe_config(
            config,
            int(options["num_experts"]),
            int(options["experts_per_token"]),
            str(options["strategy"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise moe_builder.MoEBuilderError("The source configuration cannot be represented by the current Mixtral adapter: " + str(exc)) from exc


def _moe_ensure_model(job_id: str, model: str, options: dict[str, Any],
                      update: Any) -> Path:
    cached_path, config = _moe_read_model_config(model)
    _moe_validate_architecture(config, options)
    if cached_path is not None:
        update(8, "Using the existing local model checkpoint")
        return cached_path

    update(4, "Compatible architecture found. Downloading the Hugging Face checkpoint.")
    def report(downloaded: int, total: int | None, filename: str) -> None:
        if total and total > 0:
            fraction = max(0.0, min(1.0, downloaded / total))
            percent = 4 + int(fraction * 24)
        else:
            percent = 5
        detail = "Downloading model weights"
        if filename:
            detail += " · " + Path(filename).name[:90]
        update(percent, detail)
    try:
        snapshot = forge._snapshot_download_model(model, report)
    except Exception as exc:
        raise RuntimeError("Model download failed: " + str(exc)) from exc
    path = Path(snapshot).expanduser().resolve()
    if not (path / "config.json").is_file():
        raise RuntimeError("The download finished without a usable config.json.")
    return path


def _moe_fuse_training_run(run_id: str, source_path: Path, workspace: Path) -> Path:
    _run_dir, _record, adapter = _moe_run_record(run_id)
    fused = workspace / "fused-base-model"
    command = [
        sys.executable, "-m", "mlx_lm", "fuse",
        "--model", str(source_path),
        "--adapter-path", str(adapter),
        "--save-path", str(fused),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=7200)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Merging the selected training run exceeded the two-hour safety limit.") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout or "mlx_lm fuse returned a nonzero exit code.")[-1200:]
        raise RuntimeError("Could not merge the completed MLX training run into its base model: " + detail)
    if not fused.is_dir() or not (fused / "config.json").is_file():
        raise RuntimeError("Adapter fusion finished without producing a complete model folder.")
    return fused


def _run_moe_build(job_id: str, options: dict[str, Any]) -> None:
    record = _json(_moe_job_path(job_id), {})
    record.update({"status": "running", "progress": 1, "message": "Checking source and model architecture"})
    _save_moe_job(record)

    def update(progress: int, message: str) -> None:
        record.update({
            "progress": max(0, min(100, int(progress))),
            "message": str(message),
            "updated_at": forge.now(),
        })
        _save_moe_job(record)

    workspace = MOE_BUILDS / (job_id + "-work")
    try:
        workspace.mkdir(parents=True, exist_ok=False)
        source_type = str(options.get("source_type") or "base_model")
        training_run_id = options.get("training_run_id") if source_type == "training_run" else None
        if training_run_id:
            _run_dir, run_record, _adapter = _moe_run_record(str(training_run_id))
            source_model = str(run_record.get("model") or "").strip()
            if not source_model:
                raise RuntimeError("The selected completed run does not identify its base model.")
            record["source_model"] = source_model
            record["model"] = source_model
            record["training_run_id"] = str(training_run_id)
            _save_moe_job(record)
        else:
            source_model = str(options.get("model") or "").strip()
            if not source_model:
                raise RuntimeError("Enter a Hugging Face model ID or local checkpoint folder.")

        source_path = _moe_ensure_model(job_id, source_model, options, update)
        if training_run_id:
            update(30, "Merging the successful training run into a temporary base checkpoint")
            source_path = _moe_fuse_training_run(str(training_run_id), source_path, workspace)
        update(34, "Inspecting the complete checkpoint and estimating MoE size")
        inspection = moe_builder.inspect_dense_model(source_path)
        if not inspection["supported"]:
            raise moe_builder.MoEBuilderError(inspection["reason"])
        estimates = moe_builder.estimate_moe_size(
            inspection,
            int(options["num_experts"]),
            int(options["experts_per_token"]),
            str(options["strategy"]),
        )
        output_name = forge.safe_id(str(options.get("output_name") or "moe-model"))
        target = (forge.MODELS / output_name).resolve()
        if target == forge.MODELS.resolve() or forge.MODELS.resolve() not in target.parents:
            raise RuntimeError("The output name must resolve to a folder inside Forge's local models directory.")
        if target.exists():
            raise RuntimeError("That output folder already exists. Change the output name and start again.")
        record.update({
            "source": str(source_path),
            "output_path": str(target),
            "estimates": estimates,
            "inspection": inspection,
        })
        _save_moe_job(record)

        def conversion_progress(progress: int, message: str) -> None:
            update(34 + int(max(0, min(100, progress)) * 0.65), message)

        result = moe_builder.convert_dense_checkpoint(
            source_path, target,
            num_experts=int(options["num_experts"]),
            experts_per_token=int(options["experts_per_token"]),
            strategy=str(options["strategy"]),
            seed=int(options["seed"]),
            progress=conversion_progress,
        )
        result.update({
            "source_model": source_model,
            "training_run_id": training_run_id,
            "router_status": "initialized_randomly",
            "requires_specialization_training": True,
        })
        record.update({
            "status": "completed",
            "progress": 100,
            "message": "MoE checkpoint created. Router and expert specialization still require training.",
            "result": result,
            "requires_specialization_training": True,
            "export_formats": ["mlx", "gguf", "ternary", "ternary_mlx", "huggingface"],
            "ended_at": forge.now(),
        })
    except Exception as exc:
        record.update({
            "status": "failed",
            "progress": int(record.get("progress") or 0),
            "message": "MoE build failed",
            "error": str(exc) or exc.__class__.__name__,
            "ended_at": forge.now(),
        })
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
        _save_moe_job(record)


def _moe_source_path(model: str) -> Path:
    candidate = Path(model).expanduser()
    if candidate.is_dir():
        return candidate.resolve()
    try:
        cached = forge._resolve_cached_model_path(model)
    except Exception:
        cached = None
    if cached and Path(cached).is_dir():
        return Path(cached).resolve()
    raise HTTPException(
        404,
        "No complete local checkpoint was found. Use Start to let Forge download a compatible Hugging Face model automatically.",
    )


@router.get("/api/lab/moe-builder/sources")
def moe_builder_sources() -> dict[str, Any]:
    training_runs = []
    for record_path in forge.RUNS.glob("*/run.json"):
        run = _json(record_path)
        if not isinstance(run, dict) or run.get("status") != "completed":
            continue
        if run.get("compute_target", "local") != "local":
            continue
        run_id = str(run.get("id") or record_path.parent.name)
        try:
            _run_dir, verified, adapter = _moe_run_record(run_id)
        except HTTPException:
            continue
        training_runs.append({
            "id": run_id,
            "model": str(verified.get("model") or ""),
            "fine_tune_type": verified.get("fine_tune_type") or "adapter",
            "training_mode": verified.get("training_mode") or "training",
            "created_at": verified.get("created_at") or "",
            "adapter_bytes": _dir_size(adapter),
        })
    training_runs.sort(key=lambda item: item.get("created_at") or "", reverse=True)

    cached_models = []
    try:
        for item in forge.cache_model_details():
            if item.get("complete"):
                cached_models.append({
                    "id": str(item.get("id") or ""),
                    "name": str(item.get("name") or item.get("id") or ""),
                })
    except Exception:
        pass
    return {"training_runs": training_runs, "cached_models": cached_models}


@router.post("/api/lab/moe-builder/inspect")
def inspect_moe_source(body: MoEInspectRequest) -> dict[str, Any]:
    source = _moe_source_path(body.model)
    try:
        return moe_builder.inspect_dense_model(source)
    except moe_builder.MoEBuilderError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/api/lab/moe-builder/build")
def start_moe_build(body: MoEBuildRequest) -> dict[str, Any]:
    if body.source_type not in {"base_model", "training_run"}:
        raise HTTPException(400, "Choose a base model or a successful local training run.")
    if body.strategy not in {"split", "replicate"}:
        raise HTTPException(400, "Choose split or replicate for expert initialization.")
    if body.experts_per_token >= body.num_experts:
        raise HTTPException(400, "Experts per token must be lower than the total expert count.")
    source_model = str(body.model or "").strip()
    training_run_id = None
    if body.source_type == "training_run":
        if not body.training_run_id:
            raise HTTPException(400, "Choose a successful local training run.")
        _run_dir, run_record, _adapter = _moe_run_record(body.training_run_id)
        source_model = str(run_record.get("model") or "").strip()
        if not source_model:
            raise HTTPException(400, "The selected training run does not identify its base model.")
        training_run_id = forge.safe_id(body.training_run_id)
    elif not source_model:
        raise HTTPException(400, "Enter a Hugging Face model ID or local checkpoint folder.")

    output_name = forge.safe_id(body.output_name)
    target = (forge.MODELS / output_name).resolve()
    if target == forge.MODELS.resolve() or forge.MODELS.resolve() not in target.parents:
        raise HTTPException(400, "Choose a valid output folder name.")
    if target.exists():
        raise HTTPException(409, "That output folder already exists. Choose a different output name.")
    job_id = uuid.uuid4().hex[:12]
    options = body.model_dump()
    options["model"] = source_model
    options["training_run_id"] = training_run_id
    record = {
        "id": job_id,
        "kind": "moe_conversion",
        "status": "queued",
        "progress": 0,
        "message": "Queued for architecture check",
        "source_type": body.source_type,
        "source_model": source_model,
        "model": source_model,
        "training_run_id": training_run_id,
        "output_name": output_name,
        "options": options,
        "created_at": forge.now(),
    }
    _save_moe_job(record)
    worker = threading.Thread(
        target=_run_moe_build,
        args=(job_id, options),
        daemon=True,
        name="forge-moe-" + job_id,
    )
    worker.start()
    return {"job": record}


@router.get("/api/lab/moe-builder/jobs/{job_id}")
def moe_build_status(job_id: str) -> dict[str, Any]:
    record = _json(_moe_job_path(job_id))
    if not isinstance(record, dict):
        raise HTTPException(404, "MoE build job not found.")
    return {"job": record}

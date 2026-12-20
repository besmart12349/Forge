"""GDPval public-subset loading and artifact-oriented evaluation helpers."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable


GDPVAL_DATASET = "openai/gdpval"
# "main" is resolved to a commit SHA for every online run. Cached/offline runs
# reuse the resolved SHA recorded in the local manifest.
GDPVAL_REVISION = "main"
GDPVAL_PUBLIC_TASK_COUNT = 220
GDPVAL_FULL_TASK_COUNT = 1320


def _text(row: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def task_id(row: dict[str, Any], index: int) -> str:
    value = _text(row, "task_id", "id", "taskId", "uuid")
    return value or "gdpval-" + str(index + 1)


def normalize_task(row: dict[str, Any], index: int) -> dict[str, Any]:
    """Normalize known GDPval schemas without hiding unknown fields."""
    prompt = _text(row, "prompt", "task", "task_prompt", "instruction", "question")
    rubric = _text(row, "rubric", "grading_rubric", "criteria", "evaluation_rubric")
    sector = _text(row, "sector", "occupation_sector", "domain")
    occupation = _text(row, "occupation", "job", "occupation_name")
    attachments = row.get("attachments") or row.get("reference_files") or row.get("files") or []
    if isinstance(attachments, str):
        attachments = [attachments]
    if not isinstance(attachments, list):
        attachments = []

    mature = bool(row.get("sexual_content") or row.get("intoxicant_related"))
    safety_text = " ".join(str(row.get(key, "")) for key in
                           ("safety_category", "content_category", "tags", "prompt", "task_prompt"))
    if re.search(r"\b(sexual|explicit sexual|pornographic)\b", safety_text, re.I):
        mature = True
    if re.search(r"\b(drug|drugs|alcohol|intoxicant|intoxication)\b", safety_text, re.I):
        mature = True

    return {
        "task_id": task_id(row, index),
        "prompt": prompt,
        "rubric": rubric,
        "sector": sector or "Unspecified",
        "occupation": occupation or "Unspecified",
        "attachments": [str(item) if not isinstance(item, dict) else str(item.get("path") or item.get("url") or item.get("name") or "") for item in attachments],
        "safety_filtered": mature,
        "raw": row,
    }


def is_safety_filtered(task: dict[str, Any]) -> bool:
    return bool(task.get("safety_filtered"))


def filter_tasks(tasks: list[dict[str, Any]], exclude_mature: bool = True) -> dict[str, Any]:
    excluded = [task for task in tasks if exclude_mature and is_safety_filtered(task)]
    included = [task for task in tasks if not exclude_mature or not is_safety_filtered(task)]
    return {
        "tasks": included,
        "included_count": len(included),
        "excluded_count": len(excluded),
        "excluded_task_ids": [task["task_id"] for task in excluded],
        "subset_type": "safety_filtered" if exclude_mature else "public_gold",
    }


def resolve_revision(cache_dir: Path, offline: bool = False) -> str:
    manifest = cache_dir / "dataset_revision.json"
    if manifest.exists():
        try:
            cached = json.loads(manifest.read_text(encoding="utf-8")).get("revision")
            if isinstance(cached, str) and re.fullmatch(r"[0-9a-f]{40}", cached):
                if offline:
                    return cached
        except Exception:
            pass
    if offline:
        raise RuntimeError("GDPval is unavailable offline: no pinned dataset revision is cached.")
    try:
        from huggingface_hub import HfApi
        resolved = HfApi().dataset_info(GDPVAL_DATASET, revision=GDPVAL_REVISION).sha
        if not resolved:
            raise RuntimeError("Hugging Face did not return a dataset revision.")
    except Exception as exc:
        raise RuntimeError("Could not resolve and pin the GDPval dataset revision: " + str(exc)) from exc
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "dataset": GDPVAL_DATASET,
        "revision": resolved,
        "resolved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, indent=2), encoding="utf-8")
    return resolved


def load_gdpval_tasks(cache_dir: Path, offline: bool = False) -> dict[str, Any]:
    """Load and normalize tasks; snapshots include reference/attachment files."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    revision = resolve_revision(cache_dir, offline=offline)
    try:
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(
            repo_id=GDPVAL_DATASET,
            repo_type="dataset",
            revision=revision,
            cache_dir=str(cache_dir / "hub"),
            local_dir=str(cache_dir / "dataset"),
            local_dir_use_symlinks=False,
            resume_download=True,
        ))
    except Exception as exc:
        raise RuntimeError("GDPval dataset snapshot could not be downloaded or resumed: " + str(exc)) from exc

    try:
        from datasets import load_dataset
        dataset = load_dataset(GDPVAL_DATASET, split="train", revision=revision,
                               cache_dir=str(cache_dir / "datasets"))
    except Exception as exc:
        raise RuntimeError("GDPval metadata could not be loaded at pinned revision " + revision + ": " + str(exc)) from exc

    tasks = [normalize_task(dict(row), index) for index, row in enumerate(dataset)]
    files = sorted(str(path.relative_to(snapshot)) for path in snapshot.rglob("*") if path.is_file())
    missing_assets = []
    for task in tasks:
        task["attachment_status"] = {}
        for name in task["attachments"]:
            if not name:
                continue
            matches = [f for f in files if f == name or f.endswith("/" + name)]
            task["attachment_status"][name] = "present" if matches else "missing"
            if not matches:
                missing_assets.append({"task_id": task["task_id"], "attachment": name})
    return {
        "tasks": tasks,
        "revision": revision,
        "snapshot": str(snapshot),
        "files": files,
        "missing_assets": missing_assets,
        "public_subset_declared": len(tasks) == GDPVAL_PUBLIC_TASK_COUNT,
    }


def _deliverable_name(task_id_value: str, row: dict[str, Any]) -> str:
    output = str(row.get("expected_output") or row.get("deliverable_type") or "").lower()
    suffix = {
        "spreadsheet": ".xlsx", "csv": ".csv", "presentation": ".pptx",
        "slide deck": ".pptx", "document": ".docx", "text": ".txt",
        "html": ".html", "json": ".json", "code": ".py",
    }
    chosen = ".md"
    for kind, candidate in suffix.items():
        if kind in output:
            chosen = candidate
            break
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id_value).strip("_.") or "task"
    return safe + chosen


def run_gdpval_tasks(request: dict[str, Any], folder: Path,
                     generate: Callable[[list[dict[str, str]], int], str],
                     cache_dir: Path) -> dict[str, Any]:
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started = time.monotonic()
    loaded = load_gdpval_tasks(cache_dir, offline=bool(request.get("offline")))
    selected_ids = set(request.get("task_ids") or [])
    tasks = loaded["tasks"]
    if selected_ids:
        tasks = [task for task in tasks if task["task_id"] in selected_ids]
    safety = filter_tasks(tasks, exclude_mature=bool(request.get("exclude_mature", True)))
    tasks = safety["tasks"]
    artifacts_dir = folder / "gdpval_artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for task in tasks:
        missing = [name for name, status in task["attachment_status"].items() if status == "missing"]
        if missing:
            results.append({
                "task_id": task["task_id"], "sector": task["sector"], "occupation": task["occupation"],
                "status": "missing_assets", "missing_assets": missing,
                "grading_status": "unavailable",
            })
            continue
        requested_type = str(task["raw"].get("expected_output") or task["raw"].get("deliverable_type") or "").lower()
        if any(kind in requested_type for kind in ("spreadsheet", "presentation", "slide deck", "document", "xlsx", "docx", "pptx")):
            results.append({
                "task_id": task["task_id"], "sector": task["sector"], "occupation": task["occupation"],
                "status": "unsupported_task_type",
                "unsupported_type": requested_type,
                "grading_status": "unavailable",
            })
            continue
        prompt = (
            "GDPval work task. Preserve the task's real-world deliverable requirements.\n\n"
            "Prompt:\n" + (task["prompt"] or "[missing prompt]") + "\n\n"
            "Rubric:\n" + (task["rubric"] or "[rubric not provided]") + "\n\n"
            "Available reference files:\n" + (
                "\n".join("- " + name for name in task["attachments"]) or "[none]"
            )
        )
        try:
            output = generate([{"role": "user", "content": prompt}], int(request.get("max_new_tokens", 2048)))
            name = _deliverable_name(task["task_id"], task["raw"])
            artifact = artifacts_dir / name
            artifact.write_text(output if isinstance(output, str) else str(output), encoding="utf-8")
            results.append({
                "task_id": task["task_id"], "sector": task["sector"], "occupation": task["occupation"],
                "status": "completed", "artifact": str(artifact),
                "artifact_name": name, "grading_status": "human_review_required",
            })
        except Exception as exc:
            results.append({
                "task_id": task["task_id"], "sector": task["sector"], "occupation": task["occupation"],
                "status": "error", "error": str(exc)[:1200],
                "grading_status": "unavailable",
            })

    completed = sum(item["status"] == "completed" for item in results)
    skipped = sum(item["status"] == "missing_assets" for item in results)
    unsupported = sum(item["status"] == "unsupported_task_type" for item in results)
    errors = sum(item["status"] == "error" for item in results)
    return {
        "benchmark": "gdpval",
        "name": "OpenAI GDPval",
        "dataset": GDPVAL_DATASET,
        "dataset_revision": loaded["revision"],
        "public_subset_declared": loaded["public_subset_declared"],
        "public_subset_task_count": GDPVAL_PUBLIC_TASK_COUNT,
        "full_research_task_count": GDPVAL_FULL_TASK_COUNT,
        "subset_type": safety["subset_type"],
        "safety_filter": {
            "exclude_sexual_content": True,
            "exclude_intoxicant_related_content": True,
            "included_count": safety["included_count"],
            "excluded_count": safety["excluded_count"],
            "excluded_task_ids": safety["excluded_task_ids"],
        },
        "total": len(tasks),
        "completed": completed,
        "skipped": skipped,
        "unsupported": unsupported,
        "errors": errors,
        "results": results,
        "missing_assets": loaded["missing_assets"],
        "grading_status": "human_review_required",
        "grading_disclaimer": "No official stable automated GDPval grader is claimed. Exported deliverables require expert/human comparison.",
        "model": request.get("model"),
        "runtime": request.get("runtime"),
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "duration_seconds": round(time.monotonic() - started, 1),
        "offline": bool(request.get("offline")),
    }


def export_gdpval_json(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def export_gdpval_csv(result: dict[str, Any], path: Path) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["task_id", "sector", "occupation", "status", "artifact", "error",
              "grading_status", "missing_assets", "unsupported_type"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in result.get("results", []):
            writer.writerow({field: item.get(field, "") for field in fields})

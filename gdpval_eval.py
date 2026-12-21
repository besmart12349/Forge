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


def _resolve_snapshot_attachment(snapshot: Path, name: str) -> tuple[Path | None, str]:
    """Resolve a dataset attachment without allowing paths outside the snapshot."""
    from urllib.parse import unquote, urlparse

    raw = str(name or "").strip()
    if "://" in raw:
        raw = urlparse(raw).path
    raw = unquote(raw).replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    if not raw or raw.startswith("/") or any(part == ".." for part in raw.split("/")):
        return None, "unsafe_path"

    root = snapshot.expanduser().resolve()
    relative = Path(*[part for part in raw.split("/") if part not in {"", "."}])
    direct = root / relative

    def inside_root(candidate: Path) -> bool:
        try:
            candidate.resolve().relative_to(root)
            return candidate.is_file()
        except (OSError, ValueError):
            return False

    if inside_root(direct):
        return direct.resolve(), "present"

    wanted = relative.as_posix()
    basename = relative.name
    matches: list[Path] = []
    try:
        for candidate in root.rglob("*"):
            if not candidate.is_file():
                continue
            try:
                rel = candidate.relative_to(root).as_posix()
            except ValueError:
                continue
            if rel == wanted or rel.endswith("/" + wanted):
                if inside_root(candidate):
                    matches.append(candidate.resolve())
        if not matches:
            for candidate in root.rglob(basename):
                if inside_root(candidate):
                    matches.append(candidate.resolve())
    except OSError:
        return None, "unavailable"
    unique = sorted(set(matches))
    if len(unique) == 1:
        return unique[0], "present"
    if len(unique) > 1:
        return None, "ambiguous"
    return None, "missing"


MAX_REFERENCE_FILE_BYTES = 8 * 1024 * 1024
MAX_REFERENCE_ARCHIVE_BYTES = 32 * 1024 * 1024
MAX_REFERENCE_FILE_CHARS = 12000
MAX_REFERENCE_TOTAL_CHARS = 48000


def _xml_text(payload: bytes) -> str:
    import xml.etree.ElementTree as ET
    root = ET.fromstring(payload)
    return "\n".join(value.strip() for value in root.itertext() if value and value.strip())


def _extract_xlsx_text(path: Path) -> str:
    import xml.etree.ElementTree as ET
    import zipfile

    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if sum(item.file_size for item in infos) > MAX_REFERENCE_ARCHIVE_BYTES:
            raise ValueError("XLSX reference expands beyond the safe extraction limit.")
        names = set(archive.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(node.itertext()) for node in root if node.tag.endswith("}si")]
        sheets = sorted(
            name for name in names
            if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)
        )
        output: list[str] = []
        for sheet in sheets[:30]:
            root = ET.fromstring(archive.read(sheet))
            for row in root.iter():
                if not row.tag.endswith("}row"):
                    continue
                values: list[str] = []
                for cell in row:
                    if not cell.tag.endswith("}c"):
                        continue
                    kind = cell.attrib.get("t", "")
                    value_node = next((node for node in cell if node.tag.endswith("}v")), None)
                    if kind == "inlineStr":
                        value = "".join(text for node in cell if node.tag.endswith("}is") for text in node.itertext())
                    elif value_node is not None:
                        value = value_node.text or ""
                        if kind == "s":
                            try:
                                value = shared[int(value)]
                            except (ValueError, IndexError):
                                value = ""
                    else:
                        value = ""
                    values.append(value)
                if any(values):
                    output.append(" | ".join(values))
        return "\n".join(output)


def _extract_reference_text(path: Path) -> tuple[str | None, str | None]:
    """Extract bounded text from supported GDPval reference assets.

    Binary formats that need a vision or specialized runtime are reported as
    unsupported instead of being represented to the model as if it had read them.
    """
    suffix = path.suffix.lower()
    try:
        if path.stat().st_size > MAX_REFERENCE_FILE_BYTES:
            return None, "file_too_large"
        if suffix in {".txt", ".md", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml",
                      ".xml", ".html", ".htm", ".rtf", ".log"}:
            value = path.read_text(encoding="utf-8-sig", errors="replace")
            if suffix in {".html", ".htm"}:
                import html
                value = html.unescape(re.sub(r"<[^>]+>", " ", value))
            elif suffix == ".rtf":
                value = re.sub(r"\\'[0-9a-fA-F]{2}|\\[a-zA-Z]+-?\d* ?|[{}]", " ", value)
        elif suffix == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            value = "\n".join((page.extract_text() or "") for page in reader.pages[:30])
        elif suffix in {".docx", ".pptx"}:
            import zipfile
            member = "word/document.xml" if suffix == ".docx" else None
            with zipfile.ZipFile(path) as archive:
                infos = archive.infolist()
                if sum(item.file_size for item in infos) > MAX_REFERENCE_ARCHIVE_BYTES:
                    return None, "file_too_large"
                if member:
                    value = _xml_text(archive.read(member))
                else:
                    slides = sorted(
                        name for name in archive.namelist()
                        if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
                    )
                    value = "\n".join(_xml_text(archive.read(name)) for name in slides[:30])
        elif suffix == ".xlsx":
            value = _extract_xlsx_text(path)
        else:
            return None, "unsupported_format"
    except Exception as exc:
        return None, "read_error: " + str(exc)[:240]

    value = value.strip()
    if not value:
        return None, "no_extractable_text"
    return value[:MAX_REFERENCE_FILE_CHARS], None


def load_gdpval_tasks(cache_dir: Path, offline: bool = False) -> dict[str, Any]:
    """Load and normalize tasks, resolve their reference assets, and pin the snapshot."""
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
        task["attachment_paths"] = {}
        for name in task["attachments"]:
            if not name:
                continue
            path, status = _resolve_snapshot_attachment(snapshot, name)
            task["attachment_status"][name] = status
            if path is not None:
                task["attachment_paths"][name] = str(path)
            else:
                missing_assets.append({
                    "task_id": task["task_id"], "attachment": name, "status": status,
                })
    return {
        "tasks": tasks,
        "revision": revision,
        "snapshot": str(snapshot),
        "files": files,
        "missing_assets": missing_assets,
        "public_subset_declared": len(tasks) == GDPVAL_PUBLIC_TASK_COUNT,
    }


def _reference_context(task: dict[str, Any], snapshot: Path) -> tuple[str, list[str], list[dict[str, str]]]:
    """Return extracted attachment text and explicit file errors for one task."""
    sections: list[str] = []
    included: list[str] = []
    unavailable: list[dict[str, str]] = []
    paths = task.get("attachment_paths") or {}
    statuses = task.get("attachment_status") or {}
    remaining = MAX_REFERENCE_TOTAL_CHARS

    for name in task.get("attachments") or []:
        if remaining <= 0:
            unavailable.append({"attachment": name, "reason": "task_reference_text_limit"})
            continue
        path_value = paths.get(name)
        path = Path(path_value) if path_value else None
        status = statuses.get(name)
        if path is None and status not in {"missing", "ambiguous", "unsafe_path", "unavailable"}:
            path, status = _resolve_snapshot_attachment(snapshot, name)
        if status != "present" or path is None or not path.is_file():
            unavailable.append({"attachment": name, "reason": status or "missing"})
            continue
        value, error = _extract_reference_text(path)
        if error:
            unavailable.append({"attachment": name, "reason": error})
            continue
        clipped = (value or "")[:min(MAX_REFERENCE_FILE_CHARS, remaining)]
        sections.append("### " + str(name) + "\n" + clipped)
        included.append(str(name))
        remaining -= len(clipped)

    return "\n\n".join(sections), included, unavailable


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
        unavailable_assets = [
            {"attachment": name, "reason": status}
            for name, status in (task.get("attachment_status") or {}).items()
            if status != "present"
        ]
        if unavailable_assets:
            missing_only = all(item["reason"] == "missing" for item in unavailable_assets)
            results.append({
                "task_id": task["task_id"], "sector": task["sector"], "occupation": task["occupation"],
                "status": "missing_assets" if missing_only else "reference_assets_unavailable",
                "missing_assets": unavailable_assets,
                "grading_status": "unavailable",
            })
            continue
        reference_text, reference_files_used, unsupported_references = _reference_context(
            task, Path(loaded["snapshot"])
        )
        if unsupported_references:
            results.append({
                "task_id": task["task_id"], "sector": task["sector"], "occupation": task["occupation"],
                "status": "unsupported_reference_files", "reference_file_errors": unsupported_references,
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
            "Reference file contents (extracted from the dataset snapshot):\n" + (
                reference_text or "[none]"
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
                "artifact_name": name, "reference_files_used": reference_files_used,
                "grading_status": "human_review_required",
            })
        except Exception as exc:
            results.append({
                "task_id": task["task_id"], "sector": task["sector"], "occupation": task["occupation"],
                "status": "error", "error": str(exc)[:1200],
                "grading_status": "unavailable",
            })

    completed = sum(item["status"] == "completed" for item in results)
    skipped = sum(item["status"] in {"missing_assets", "reference_assets_unavailable"} for item in results)
    unsupported = sum(item["status"] in {"unsupported_task_type", "unsupported_reference_files"} for item in results)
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
              "grading_status", "missing_assets", "unsupported_type",
              "reference_files_used", "reference_file_errors"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in result.get("results", []):
            writer.writerow({field: item.get(field, "") for field in fields})

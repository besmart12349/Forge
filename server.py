Warning: truncated output (original token count: 36904)
Total output lines: 2833

#!/usr/bin/env python3
"""Forge local web harness. Model files and jobs stay on this machine."""
from __future__ import annotations
import csv, importlib.util, json, os, platform, re, select, shlex, shutil, signal, subprocess, sys, tarfile, tempfile, threading, time, uuid, urllib.error, urllib.parse, urllib.request, io, zipfile
from collections import deque
from pathlib import Path
from typing import Any
import psutil
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from bench_scoring import compare_predictions
from benchmark_eval import BENCHMARKS, SUPPORTED_BENCHMARKS
import deps
from engines import DEFAULT_OLLAMA, ENGINES, REMOTE_ENGINES, EngineError, remote_engine, split_thinking, test_connection, transformers_status, validate_endpoint
from param_count import count_model_parameters, count_summary
from reasoning import (
    REASONING_EMPHASIS, REASONING_EFFORTS, apply_reasoning_emphasis,
    normalize_structured_reasoning_rows, reasoning_stats,
)

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ["FORGE_DATA_DIR"]).expanduser() if os.environ.get("FORGE_DATA_DIR") else ROOT / "forge-data"  # tests point this at a temp folder
DATASETS, RUNS, MODELS, EVALUATIONS, EXPORTS = DATA / "datasets", DATA / "runs", DATA / "models", DATA / "evaluations", DATA / "exports"
for folder in (DATASETS, RUNS, MODELS, EVALUATIONS, EXPORTS): folder.mkdir(parents=True, exist_ok=True)
FORGE_VERSION = "0.3.0"
app = FastAPI(title="Forge by Foundation", version=FORGE_VERSION)
SERVER_INSTANCE_ID = uuid.uuid4().hex
LOCK = threading.RLock()
JOBS: dict[str, dict[str, Any]] = {}
PROCESSES: dict[str, subprocess.Popen[str]] = {}
PROCESS_SAMPLERS: dict[int, psutil.Process] = {}
METRIC_HISTORY: deque[dict[str, Any]] = deque(maxlen=90)
DEFAULT_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
_STATUS = {"time": 0.0, "value": None}

def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")

SSH_HOST_RE = r"[A-Za-z0-9_.@][A-Za-z0-9_.@-]{0,254}"

def safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value or ""):
        raise HTTPException(400, "Invalid identifier")
    return value

def tail_error(text: str) -> str:
    return "\n".join([line.strip() for line in text.splitlines() if line.strip()][-8:]) or "Process exited without an error message."


ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
STEP_RE = re.compile(r"(?:Iter|Step)\s*[:#]?\s*(\d+)(?:\s*/\s*(\d+))?", re.I)
TRAIN_LOSS_RE = re.compile(r"Train\s+loss\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.I)
VAL_LOSS_RE = re.compile(r"Val(?:idation)?\s+loss\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.I)
FORGE_LOSS_RE = re.compile(r"\bloss=([0-9]+(?:\.[0-9]+)?)")
# Thousands separators are allowed only as ",ddd" groups, and a number may not start mid-token.
# Without this, "It/sec 0.512, Tokens/sec 456.789" matched "512," and reported 512 tokens/sec.
_NUMBER = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
TOKENS_SEC_RE = re.compile(r"Tokens?/sec\s*[:=]?\s*" + _NUMBER + r"|(?<![\d.])" + _NUMBER + r"\s*tokens?/sec", re.I)
TRAINED_TOKENS_RE = re.compile(r"\bTrained\s+Tokens\s*[:=]?\s*([\d,]+)\b", re.I)
PEAK_MEM_RE = re.compile(r"(?:peak\s+)?mem(?:ory)?\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*(GB|GiB|MB|MiB)", re.I)
# mlx-lm 0.30+ prints a live table instead of "Iter N: Train loss ..." lines:
#   "  100    2.345 ▼    1,234    12.3k"  (step, loss, tokens/sec, trained tokens)
#   "  200    val 2.100    1.23s"          (step, validation loss, time)
MLX_TABLE_TRAIN_RE = re.compile(r"^\s*(\d+)\s+([0-9]+\.[0-9]+)\s*[▲▼]?\s+([0-9][0-9,]*)\s+([0-9]+(?:\.[0-9]+)?k)\s*$")
MLX_TABLE_VAL_RE = re.compile(r"^\s*(\d+)\s+val\s+([0-9]+\.[0-9]+)\s+[0-9.]+s\s*$", re.I)
ACCURACY_RE = re.compile(r"accuracy\s+([0-9]+(?:\.[0-9]+)?)%")


def _set_step(job: dict[str, Any], step: int) -> None:
    job["step"] = step
    iterations = job.get("iterations")
    if iterations:
        job["progress"] = min(99, round(100 * step / iterations))


POINT_CAP = 2000


def _number(value: Any) -> float | None:
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return None


def _apply_line(job: dict[str, Any], line: str) -> None:
    """apply_log_line plus history: one loss point per new step, and one per new validation loss."""
    before_step, before_val = job.get("step"), job.get("val_loss")
    apply_log_line(job, line)
    step = job.get("step")
    if step is None:
        return
    stamp = round(time.time(), 1)
    if step != before_step and job.get("loss") is not None:
        points = job.setdefault("loss_points", [])
        points.append({"step": step, "loss": _number(job.get("loss")), "tps": _number(job.get("tokens_per_second")), "t": stamp})
        del points[:-POINT_CAP]
    if job.get("val_loss") is not None and job.get("val_loss") != before_val:
        points = job.setdefault("val_points", [])
        points.append({"step": step, "loss": _number(job.get("val_loss")), "t": stamp})
        del points[:-POINT_CAP]


def apply_log_line(job: dict[str, Any], raw: str) -> None:
    """Update a job's progress, loss, speed, memory, and results from one process output line.

    Understands Forge's own progress markers, legacy and current mlx-lm training
    output, the Forge CUDA worker, and the benchmark runner. Unknown lines are
    ignored. Mutates job; the caller holds LOCK.
    """
    line = ANSI_RE.sub("", raw).rstrip()
    if not line.strip():
        return
    stage = re.search(r"FORGE_PROGRESS\s+(\d{1,3})\s+(.+)", line)
    if stage:
        job["progress"] = min(99, max(0, int(stage.group(1))))
        job["current_stage"] = stage.group(2).strip()
    table_val = MLX_TABLE_VAL_RE.match(line)
    table_train = None if table_val else MLX_TABLE_TRAIN_RE.match(line)
    trained_tokens = TRAINED_TOKENS_RE.search(line)
    if trained_tokens:
        job["trained_tokens"] = int(job.get("trained_tokens_offset", 0)) + int(trained_tokens.group(1).replace(",", ""))
        job["trained_tokens_approximate"] = bool(job.get("trained_tokens_offset_approximate", False))
    elif table_train:
        job["trained_tokens"] = int(job.get("trained_tokens_offset", 0)) + round(float(table_train.group(4)[:-1]) * 1000)
        job["trained_tokens_approximate"] = True
    if table_val:
        _set_step(job, int(table_val.group(1)))
        job["val_loss"] = table_val.group(2)
    elif table_train:
        _set_step(job, int(table_train.group(1)))
        job["loss"] = table_train.group(2)
        job["tokens_per_second"] = float(table_train.group(3).replace(",", ""))
    else:
        step = STEP_RE.search(line)
        if step:
            _set_step(job, int(step.group(1)))
            if step.group(2):
                job["iterations"] = int(step.group(2))
        val = VAL_LOSS_RE.search(line)
        if val:
            job["val_loss"] = val.group(1)
        train = TRAIN_LOSS_RE.search(line)
        if train:
            job["loss"] = train.group(1)
        forge_loss = FORGE_LOSS_RE.search(line)
        if forge_loss and not train and not val:
            job["loss"] = forge_loss.group(1)
        speed = TOKENS_SEC_RE.search(line)
        if speed:
            value = speed.group(1) or speed.group(2)
            job["tokens_per_second"] = float(value.replace(",", ""))
        peak = PEAK_MEM_RE.search(line)
        if peak:
            job["peak_memory"] = peak.group(1) + " " + peak.group(2)
    accuracy = ACCURACY_RE.search(line)
    if accuracy:
        job["live_accuracy"] = float(accuracy.group(1))
    result = re.search(r"FORGE_RESULT\s+(\{.*\})", line)
    if result:
        try:
            job["results"] = json.loads(result.group(1))
        except json.JSONDecodeError:
            pass

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
THINKING_OPEN = "<thinking>"
THINKING_CLOSE = "</thinking>"


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def message_text(message: dict[str, Any]) -> str:
    """Text of a chat turn, whether content is a string or a content-block list."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(block.get("text", "")) for block in content if isinstance(block, dict) and block.get("type") == "text")
    return ""


def message_images(message: dict[str, Any]) -> list[str]:
    """Image references in a chat turn's content blocks, in order."""
    content = message.get("content")
    refs: list[str] = []
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "image_url":
                url = block.get("image_url")
                if isinstance(url, dict) and isinstance(url.get("url"), str):
                    refs.append(url["url"])
                elif isinstance(url, str):
                    refs.append(url)
            elif block.get("type") == "image" and isinstance(block.get("image"), str):
                refs.append(block["image"])
    return refs


def row_images(row: dict[str, Any]) -> list[str]:
    """All image references in a row: its images field plus its message blocks, deduplicated in order."""
    refs: list[str] = []
    if isinstance(row.get("images"), list):
        refs.extend(ref for ref in row["images"] if isinstance(ref, str))
    if isinstance(row.get("messages"), list):
        for message in row["messages"]:
            if isinstance(message, dict):
                refs.extend(message_images(message))
    seen: set[str] = set()
    unique: list[str] = []
    for ref in refs:
        if ref not in seen:
            seen.add(ref)
            unique.append(ref)
    return unique


def vision_stats(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count vision usage: rows with images, total image references, URL vs local references."""
    rows_with = refs_total = url_refs = 0
    for row in rows:
        refs = row_images(row)
        if refs:
            rows_with += 1
            refs_total += len(refs)
            url_refs += sum(1 for ref in refs if ref.startswith("http://") or ref.startswith("https://") or ref.startswith("data:"))
    return {"vision_rows": rows_with, "image_refs": refs_total, "url_images": url_refs, "local_images": refs_total - url_refs}


def think_stats(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count legacy think tags and structured reasoning metadata without mutating rows."""
    return reasoning_stats(rows)


def validate_rows(rows: list[dict[str, Any]]) -> tuple[str, list[str]]:
    if not rows:
        raise ValueError("The dataset has no examples.")
    first = rows[0]
    if isinstance(first.get("messages"), list):
        for i, row in enumerate(rows, 1):
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("Example " + str(i) + ": messages must be a non-empty array")
            if isinstance(row.get("images"), list) and any(not isinstance(ref, str) for ref in row["images"]):
                raise ValueError("Example " + str(i) + ": images must be a list of image paths or URLs")
            for m in messages:
                if not isinstance(m, dict) or not m.get("role"):
                    raise ValueError("Example " + str(i) + ": messages need role and content")
                content = m.get("content")
                reasoning_values = [m.get(key) for key in ("reasoning_content", "analysis", "reasoning", "thinking")]
                if any(value is not None and not isinstance(value, str) for value in reasoning_values):
                    raise ValueError("Example " + str(i) + ": reasoning_content, analysis, reasoning, and thinking fields must be strings")
                channel = m.get("channel")
                if channel is not None and not isinstance(channel, str):
                    raise ValueError("Example " + str(i) + ": message channel must be a string")
                has_reasoning_field = any(isinstance(value, str) and value.strip() for value in reasoning_values)
                analysis_channel = str(channel or "").lower() in {"analysis", "reasoning", "thinking", "thought"}
                if isinstance(content, str):
                    pass
                elif isinstance(content, list) and content and all(isinstance(b, dict) for b in content):
                    for block in content:
                        if block.get("type") == "text" and not isinstance(block.get("text"), str):
                            raise ValueError("Example " + str(i) + ": text blocks need string text")
                        if block.get("type") == "image_url":
                            url = block.get("image_url")
                            if not (isinstance(url, dict) and isinstance(url.get("url"), str)) and not isinstance(url, str):
                                raise ValueError("Example " + str(i) + ": image_url blocks need an image_url with a url string")
                        elif block.get("type") == "image" and not isinstance(block.get("image"), str):
                            raise ValueError("Example " + str(i) + ": image blocks need a string image path or URL")
                        elif block.get("type") not in {"text", "image_url", "image"}:
                            raise ValueError("Example " + str(i) + ": unknown content block type " + str(block.get("type")))
                elif m.get("role") == "assistant" and (has_reasoning_field or analysis_channel):
                    pass
                else:
                    raise ValueError("Example " + str(i) + ": messages need string content, text/image blocks, or an assistant reasoning field")
                if m.get("role") == "assistant" and isinstance(content, list):
                    raise ValueError("Example " + str(i) + ": assistant turns must be plain text in Forge vision datasets; images belong in user turns")
            for m in messages:
                if m.get("role") == "assistant" and think_stats([row])["unclosed_think"]:
                    raise ValueError("Example " + str(i) + ": assistant turn has an unclosed <think> block. "
                                     "Every <think> needs its </think>, or training teaches the model to never finish thinking.")
        return "chat", ["messages"]
    if "prompt" in first and "completion" in first:
        for i, row in enumerate(rows, 1):
            if not isinstance(row.get("prompt"), str) or not isinstance(row.get("completion"), str):
                raise ValueError("Example " + str(i) + ": prompt and completion must be strings")
            if think_stats([row])["unclosed_think"]:
                raise ValueError("Example " + str(i) + ": completion has an unclosed <think> block. "
                                 "Every <think> needs its </think>.")
        return "completion", ["prompt", "completion"]
    if "text" in first and all(isinstance(row.get("text"), str) for row in rows):
        for i, row in enumerate(rows, 1):
            if not row["text"].strip():
                raise ValueError("Example " + str(i) + ": text must not be empty.")
        return "text", ["text"]
    if "user" in first and "assistant" in first and all(
            isinstance(row.get("user"), str) and isinstance(row.get("assistant"), str) for row in rows):
        for i, row in enumerate(rows, 1):
            if not row["user"].strip() or not row["assistant"].strip():
                raise ValueError("Example " + str(i) + ": user and assistant must not be empty.")
        return "qa", ["user", "assistant"]
    raise ValueError("Expected JSONL with messages, prompt + completion, user + assistant, or text fields.")

def validate_training_mode(training_mode: str, dataset_format: str | None,
                             compute_target: str, fine_tune_type: str,
                             learning_rate: float) -> str | None:
    """Validate a Forge training mode. Returns an error string, or None if ok.

    CPT (continued pretraining) is loss on raw text, not instruction tuning:
    it teaches a base model a new domain, code style, or vocabulary before
    SFT. It therefore requires local MLX in Forge, and a full fine-tune at a
    high learning rate is rejected because it is the fastest way to
    catastrophically forget the base model. Chat, prompt/completion, and
    Q+A datasets are accepted for CPT: they are converted to plain text
    first (see row_to_cpt_text), so loss covers the whole document, not
    just an answer the way SFT masking does.
    """
    if training_mode not in {"sft", "cpt"}:
        return "Choose SFT or CPT training mode."
    if training_mode != "cpt":
        if dataset_format == "qa":
            return ("Q+A (user/assistant) datasets are for CPT conversion in Forge. "
                    "For SFT, upload a messages dataset instead.")
        return None
    if dataset_format not in {"text", "chat", "completion", "qa"}:
        return ("CPT needs a text, chat, prompt/completion, or Q+A dataset. "
                "It converts chat, prompt/completion, and Q+A rows to plain text first.")
    if compute_target != "local":
        return "CPT is local MLX only in Forge. Remote CUDA training is SFT LoRA only."
    if fine_tune_type == "full" and learning_rate > 0.00005:
        return ("CPT full fine-tuning needs a low learning rate (at most 0.00005) "
                "to avoid catastrophic forgetting. Use a lower rate, or LoRA/DoRA.")
    return None


def dataset_format_for(dataset_dir: Path) -> str | None:
    meta = dataset_dir / "dataset.json"
    if meta.exists():
        try:
            return json.loads(meta.read_text(encoding="utf-8")).get("format")
        except Exception:
            return None
    train_file = dataset_dir / "train.jsonl"
    if train_file.exists():
        try:
            rows = [json.loads(line) for line in train_file.read_text(encoding="utf-8").split("\n") if line.strip()]
            return validate_rows(rows)[0]
        except Exception:
            return None
    return None


def think_stats_for(dataset_dir: Path) -> dict[str, int]:
    """Return think stats for a stored dataset, or zeros if it cannot be read."""
    train_file = dataset_dir / "train.jsonl"
    zeros = {"think_rows": 0, "think_blocks": 0, "unclosed_think": 0, "reasoning_rows": 0, "reasoning_blocks": 0, "reasoning_answer_rows": 0}
    if not train_file.exists():
        return zeros
    try:
        rows = [json.loads(line) for line in train_file.read_text(encoding="utf-8").split("\n") if line.strip()]
    except Exception:
        return zeros
    return think_stats(rows)


def vision_stats_for(dataset_dir: Path) -> dict[str, int]:
    """Return vision stats for a stored dataset, or zeros if it cannot be read."""
    train_file = dataset_dir / "train.jsonl"
    if not train_file.exists():
        return {"vision_rows": 0, "image_refs": 0, "url_images": 0, "local_images": 0}
    try:
        rows = [json.loads(line) for line in train_file.read_text(encoding="utf-8").split("\n") if line.strip()]
    except Exception:
        return {"vision_rows": 0, "image_refs": 0, "url_images": 0, "local_images": 0}
    return vision_stats(rows)


def normalize_vision_row(row: dict[str, Any]) -> dict[str, Any]:
    """Rewrite a vision row to text messages plus an images list.

    This is the format VLM trainers consume (MLX-VLM and Transformers
    processors both take messages plus a separate image list): image blocks
    in user turns become the row's images, and user content becomes its
    text blocks joined. Non-vision rows pass through unchanged.
    """
    # Order matters, duplicates included: if a row references the same
    # image twice, the trainer's image list must still have two entries,
    # or its image placeholders no longer line up with the messages.
    refs: list[str] = []
    if isinstance(row.get("images"), list):
        refs.extend(ref for ref in row["images"] if isinstance(ref, str))
    if isinstance(row.get("messages"), list):
        for message in row["messages"]:
            if isinstance(message, dict):
                refs.extend(message_images(message))
    if not refs:
        return row
    messages = []
    for message in row.get("messages", []):
        if isinstance(message, dict) and isinstance(message.get("content"), list):
            messages.append({**message, "content": message_text(message)})
        else:
            messages.append(message)
    return {**row, "messages": messages, "images": refs}


def prepare_vision_data_pairs(pairs: list[tuple[dict[str, Any], Path]], out_dir: Path, filename: str, state: dict[str, Any] | None = None) -> tuple[int, int]:
    """Same as prepare_vision_data, but each row carries its own dataset folder.

    This is what makes multi-dataset vision training work: images resolve
    from the dataset each row came from, not from one folder. The optional
    state dict (resolved refs + used names) is shared across the train and
    valid calls of one run, so the same basename from two datasets cannot
    overwrite each other across the split.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    if state is None:
        state = {"resolved": {}, "used_names": set()}
    resolved: dict[tuple[str, str], str] = state["resolved"]
    used_names: set[str] = state["used_names"]
    images_count = 0

    def unique_name(name: str) -> str:
        if name not in used_names:
            used_names.add(name)
            return name
        stem, suffix = Path(name).stem, Path(name).suffix
        n = 1
        while f"{stem}-{n}{suffix}" in used_names:
            n += 1
        unique = f"{stem}-{n}{suffix}"
        used_names.add(unique)
        return unique
    out_rows: list[dict[str, Any]] = []
    for row, row_dir in pairs:
        normalized = normalize_vision_row(row)
        new_refs: list[str] = []
        for ref in normalized.get("images", []):
            # Local refs are keyed by their dataset folder: two datasets
            # can both have images/cat.jpg with different pictures.
            key = ("url", ref) if ref.startswith("http://") or ref.startswith("https://") or ref.startswith("data:") else (str(row_dir), ref)
            if key in resolved:
                new_refs.append(resolved[key])
                continue
            if ref.startswith("http://") or ref.startswith("https://"):
                name = Path(urllib.parse.urlparse(ref).path).name or ("image-" + str(images_count))
                if Path(name).suffix.lower() not in IMAGE_EXTS:
                    raise ValueError("Image URL has an unsupported extension: " + ref)
                target = images_dir / unique_name(name)
                try:
                    req = urllib.request.Request(ref, headers={"User-Agent": "Forge/1.0"})
                    with urllib.request.urlopen(req, timeout=30) as response:
                        data = response.read(20 * 1024 * 1024 + 1)
                    if len(data) > 20 * 1024 * 1024:
                        raise ValueError("Image exceeds the 20 MB download cap: " + ref)
                    target.write_bytes(data)
                except ValueError:
                    raise
                except Exception as exc:
                    raise ValueError("Could not download image " + ref + ": " + str(exc)) from exc
            elif ref.startswith("data:"):
                raise ValueError("Data-URL images cannot be used for training; upload the image file in a dataset ZIP instead.")
            else:
                candidate = (row_dir / ref).resolve()
                if not str(candidate).startswith(str(row_dir.resolve()) + os.sep):
                    raise ValueError("Image path escapes the dataset folder: " + ref)
                if not candidate.exists() or candidate.suffix.lower() not in IMAGE_EXTS:
                    raise ValueError("Image not found in the dataset folder, or unsupported type: " + ref)
                target = images_dir / unique_name(candidate.name)
                if candidate != target:
                    shutil.copyfile(candidate, target)
            resolved[key] = "images/" + target.name
            new_refs.append(resolved[key])
            images_count += 1
        if new_refs:
            normalized = {**normalized, "images": new_refs}
        out_rows.append(normalized)
    with (out_dir / filename).open("w", encoding="utf-8") as out:
        for row in out_rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(out_rows), images_count


def prepare_vision_data(rows: list[dict[str, Any]], dataset_dir: Path, out_dir: Path, filename: str) -> tuple[int, int]:
    """Single-folder form of prepare_vision_data_pairs: every row's images come from dataset_dir."""
    return prepare_vision_data_pairs([(row, dataset_dir) for row in rows], out_dir, filename)


def validate_reasoning_training(dataset_format: str | None, stats: dict[str, int]) -> str | None:
    """Require explicit reasoning examples for reasoning-focused SFT."""
    if dataset_format not in {"chat", "completion", "qa"}:
        return "Reasoning-aware SFT needs chat, prompt/completion, or Q+A data with assistant reasoning. CPT does not preserve assistant-turn boundaries."
    if stats.get("reasoning_rows", stats.get("think_rows", 0)) == 0:
        return "Reasoning-aware SFT needs examples with <think>...</think>, reasoning_content, or an assistant analysis channel."
    if stats.get("reasoning_answer_rows", 0) == 0:
        return "Reasoning examples must include a final assistant answer as well as the reasoning trace. Analysis-only examples are not sufficient."
    if stats.get("unclosed_think", 0):
        return "Reasoning data contains unclosed <think> blocks. Close every reasoning block before training."
    return None


def row_to_cpt_text(row: dict[str, Any], row_index: int = 1) -> str:
    """Render one dataset row as plain CPT text, whatever its stored format.

    This is what lets CPT take standard Q+A datasets instead of text-only
    rows. The rendering is deliberately plain and lossless about content:
    - text rows pass through unchanged;
    - chat rows become one "Role: content" block per turn, in order, so the
      question and the answer stay together as one document;
    - prompt/completion rows become the prompt followed by the completion;
    - user/assistant rows become "User: ..." followed by "Assistant: ...".
    Loss then covers the whole document, including the question/prompt. That
    is the CPT trade-off versus SFT, where loss is masked to the answer:
    CPT teaches the domain content, SFT teaches answering behaviour.
    Image references are not rendered: vision rows are rejected for CPT
    before this runs, so a row reaching here must be text-only.
    """
    if isinstance(row.get("text"), str):
        text = row["text"].strip()
        if text:
            return text
        raise ValueError(f"CPT example {row_index}: text must not be empty.")
    if isinstance(row.get("messages"), list):
        parts = []
        for message in row["messages"]:
            if not isinstance(message, dict):
                continue
            content = message_text(message).strip()
            role = str(message.get("role") or "user").strip().capitalize()
            channel = str(message.get("channel") or "").strip().lower()
            reasoning_parts = [
                str(message.get(key)).strip()
                for key in ("reasoning_content", "analysis", "reasoning", "thinking")
                if isinstance(message.get(key), str) and str(message.get(key)).strip()
            ]
            channel_is_reasoning = channel in {"analysis", "reasoning", "thinking", "thought"}
            if channel_is_reasoning and content:
                parts.append(f"{role} reasoning: {content}")
            else:
                if content:
                    parts.append(f"{role}: {content}")
            parts.extend(f"{role} reasoning: {part}" for part in reasoning_parts if part not in content)
        if parts:
            return "\n\n".join(parts)
        raise ValueError(f"CPT example {row_index}: text must not be empty.")
    if isinstance(row.get("prompt"), str) and isinstance(row.get("completion"), str):
        parts = [p.strip() for p in (row["prompt"], row["completion"]) if p.strip()]
        for key in ("reasoning_content", "analysis", "reasoning", "thinking"):
            value = row.get(key)
            if isinstance(value, str) and value.strip() and value.strip() not in parts:
                parts.insert(max(1, len(parts) - 1), "Reasoning: " + value.strip())
        if parts:
            return "\n\n".join(parts)
        raise ValueError(f"CPT example {row_index}: text must not be empty.")
    if isinstance(row.get("user"), str) and isinstance(row.get("assistant"), str):
        parts = []
        if row["user"].strip():
            parts.append(f"User: {row['user'].strip()}")
        for key in ("reasoning_content", "analysis", "reasoning", "thinking"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                parts.append("Assistant reasoning: " + value.strip())
        if row["assistant"].strip():
            parts.append(f"Assistant: {row['assistant'].strip()}")
        if parts:
            return "\n\n".join(parts)
        raise ValueError(f"CPT example {row_index}: text must not be empty.")
    raise ValueError(
        f"CPT example {row_index}: expected text, messages, prompt + completion, "
        "or user + assistant fields.")


def cpt_text_stats(dataset_dir: Path) -> tuple[int, float] | None:
    """Return (row count, mean converted-text length) for a CPT dataset, or None.

    Counts rows convertible to CPT text (text, chat, prompt/completion, Q+A),
    not only rows that already carry a text field.
    """
    train_file = dataset_dir / "train.jsonl"
    if not train_file.exists():
        return None
    lengths = []
    try:
        for line in train_file.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            lengths.append(len(row_to_cpt_text(row)))
    except Exception:
        return None
    if not lengths:
        return None
    return len(lengths), sum(lengths) / len(lengths)


def chunk_cpt_rows(rows: list[dict[str, Any]], max_seq_length: int) -> list[dict[str, Any]]:
    """Split CPT documents into manageable examples before MLX tokenizes them.

    Rows are converted to plain text first (see row_to_cpt_text), so chat,
    prompt/completion, and Q+A rows all work here, not only text rows.
    mlx-lm treats each JSONL line as one example and truncates examples to the
    configured sequence length. Chunking here avoids silently training only on
    the beginning of a long document. The character target is an approximation
    because token-to-character ratios vary across tokenizers and languages.
    Chunks carry only a text field: a converted chat row must not reach
    mlx-lm still carrying messages, or it would no longer be a CPT text row.
    """
    max_chars = max(256, min(int(max_seq_length) * 2, 32768))
    chunks: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows, 1):
        remaining = row_to_cpt_text(row, row_index)
        while len(remaining) > max_chars:
            # Prefer a whitespace boundary near the end of the window. If the
            # source is a long unbroken string, fall back to a hard boundary.
            cut = max(remaining.rfind(" ", 0, max_chars + 1),
                      remaining.rfind("\n", 0, max_chars + 1),
                      remaining.rfind("\t", 0, max_chars + 1))
            if cut < max_chars // 2:
                cut = max_chars
            part = remaining[:cut].strip()
            if part:
                chunks.append({"text": part})
            remaining = remaining[cut:].strip()
        if remaining:
            chunks.append({"text": remaining})
    if not chunks:
        raise ValueError("CPT dataset contains no non-empty text.")
    return chunks


def split_rows(rows: list[dict[str, Any]], fraction: float, seed: int | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split rows into train/valid for a held-out eval set.

    Shuffling with a fixed seed keeps the split reproducible across runs.
    Requires at least 10 rows and at least 1 valid row, so tiny datasets
    are rejected instead of silently training on almost nothing.
    """
    import random
    if len(rows) < 10:
        raise ValueError("Validation split needs at least 10 examples.")
    shuffled = list(rows)
    random.Random(seed if seed is not None else 0).shuffle(shuffled)
    n_valid = max(1, round(len(rows) * fraction))
    if n_valid >= len(rows):
        raise ValueError("Validation split is too large for this dataset.")
    return shuffled[n_valid:], shuffled[:n_valid]


def validate_training_controls(num_layers: int | None, validation_fraction: float,
                               compute_target: str) -> str | None:
    if num_layers is not None and not (num_layers == -1 or 1 <= num_layers <= 128):
        return "Layers to fine-tune must be -1 (all layers) or between 1 and 128."
    if validation_fraction < 0 or validation_fraction > 0.5:
        return "Validation fraction must be between 0 and 0.5."
    if validation_fraction > 0 and compute_target != "local":
        return "Validation split is local MLX only in Forge. Remote CUDA training uses the full dataset."
    return None


def metal_status() -> tuple[bool, str]:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False, "Local MLX training requires Apple silicon macOS."
    if importlib.util.find_spec("mlx") is None or importlib.util.find_spec("mlx_lm") is None:
        return False, "Install MLX with the Forge launcher to enable local training."
    try:
        check = subprocess.run([sys.executable, "-c", "import mlx.core as mx; print(mx.metal.is_available())"], capture_output=True, text=True, timeout=12)
        if check.returncode == 0 and check.stdout.strip().endswith("True"):
            return True, "Apple silicon GPU is ready."
        return False, "MLX is installed, but Metal is unavailable to this server process. " + tail_error(check.stderr or check.stdout)
    except Exception as exc:
        return False, "Could not access the Metal device: " + str(exc)

def cached_metal_status() -> tuple[bool, str]:
    if time.monotonic() - _STATUS["time"] > 20 or _STATUS["value"] is None:
        _STATUS["value"] = metal_status()
        _STATUS["time"] = time.monotonic()
    return _STATUS["value"]

def hub_cache_root() -> Path:
    """Resolve the Hugging Face hub cache the same way huggingface_hub does.

    The old code hardcoded ~/.cache/huggingface/hub, so any model downloaded
    with HF_HOME or HF_HUB_CACHE set elsewhere silently vanished from Forge
    (or the wrong cache was listed) depending on how Forge was launched.
    """
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def decode_hub_dir(name: str) -> str:
    """Decode a hub cache directory name back to a repo id.

    HF repo ids have exactly one slash, so split on the FIRST "--" only.
    The old code replaced every "--" with "/", corrupting ids whose model
    name itself contains "--" (org/model--v2 became org/model/v2, which
    can never be downloaded again), and the old glob dropped single-segment
    ids entirely (a dir named models--gpt2 has no second "--").
    """
    rest = name.removeprefix("models--")
    if "--" in rest:
        org, model = rest.split("--", 1)
        return org + "/" + model
    return rest


def _dir_size_unique(path: Path) -> int:
    seen: set[tuple[int, int]] = set()
    total = 0
    for root, _dirs, files in os.walk(path):
        for filename in files:
            try:
                st = os.stat(os.path.join(root, filename))
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key not in seen:
                seen.add(key)
                total += st.st_size
    return total


def _snapshot_file_count(path: Path) -> int:
    snapshots = path / "snapshots"
    if not snapshots.is_dir():
        return 0
    count = 0
    for snapshot in snapshots.iterdir():
        if not snapshot.is_dir():
            continue
        for _root, _dirs, files in os.walk(snapshot):
            count += len(files)
    return count


_MODEL_FILE_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt", ".pth")


def _local_model_dir_is_complete(path: Path) -> bool:
    return any(
        p.is_file() and (p.suffix in _MODEL_FILE_SUFFIXES or p.name in ("config.json", "adapter_config.json"))
        for p in path.iterdir()
    ) if path.is_dir() else False


def cache_model_details() -> list[dict[str, Any]]:
    """Every model Forge can actually use, with cache status.

    A hub directory only counts as a cached model when it holds at least
    one snapshot file. The old code listed any matching directory, so an
    interrupted download appeared as a ready model, then "dropped" when
    the incomplete snapshot was cleaned up or failed to load.
    """
    pins = load_cache_pins()
    details: list[dict[str, Any]] = []
    cache = hub_cache_root()
    if cache.is_dir():
        for entry in sorted(cache.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            model_id = decode_hub_dir(entry.name)
            files = _snapshot_file_count(entry)
            details.append({
                "id": model_id, "source": "hub", "path": str(entry),
                "size_bytes": _dir_size_unique(entry), "files": files,
                "complete": files > 0, "pinned": model_id in pins,
            })
    seen = {d["id"] for d in details}
    if MODELS.is_dir():
        for entry in sorted(MODELS.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or entry.name in seen:
                continue
            if not _local_model_dir_is_complete(entry):
                continue
            details.append({
                "id": entry.name, "source": "forge-data/models", "path": str(entry),
                "size_bytes": _dir_size_unique(entry), "files": 0,
                "complete": True, "pinned": entry.name in pins,
            })
    return details


def cached_models() -> list[str]:
    """Ids of complete cached models, ready to pick in the UI."""
    return sorted(d["id"] for d in cache_model_details() if d["complete"])


def _cache_pins_path() -> Path:
    return DATA / "cache-pins.json"


def load_cache_pins() -> set[str]:
    try:
        raw = json.loads(_cache_pins_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return {str(x) for x in raw} if isinstance(raw, list) else set()


def save_cache_pins(pins: set[str]) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    _cache_pins_path().write_text(json.dumps(sorted(pins), indent=2), encoding="utf-8")


def _resolve_cache_model(model_id: str) -> tuple[Path, dict[str, Any]] | None:
    """Find a cached model's directory, refusing anything outside the cache.

    model_id may contain one slash (org/name) or be a forge-data folder name.
    Anything with "..", a leading slash, or a second slash is rejected.
    """
    if not model_id or mod…16904 tokens truncated…_factory=lambda: ["arc_challenge", "mmlu"], max_length=12)
    max_samples: int = Field(default=200, ge=10, le=5000)


@app.get("/api/benchmarks")
def list_benchmarks() -> dict[str, Any]:
    return {"benchmarks": [{
        "id": key, "name": spec["name"], "metric": spec["metric"],
        "dataset": spec["dataset"], "category": spec.get("category"),
    } for key, spec in BENCHMARKS.items()]}


def _save_autotrain(run_id: str) -> None:
    with LOCK:
        pipeline = json.loads(json.dumps(JOBS.get(run_id, {}).get("autotrain") or {}))
    path = RUNS / run_id / "run.json"
    if pipeline and path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        record["autotrain"] = pipeline
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def _set_pipeline(run_id: str, **fields: Any) -> None:
    with LOCK:
        JOBS[run_id].setdefault("autotrain", {}).update(fields)
    _save_autotrain(run_id)


def _update_result(run_id: str, benchmark: str, **fields: Any) -> None:
    with LOCK:
        results = JOBS[run_id].setdefault("autotrain", {}).setdefault("results", [])
        row = next((item for item in results if item["benchmark"] == benchmark), None)
        if row is None:
            row = {"benchmark": benchmark}
            results.append(row)
        row.update(fields)
    _save_autotrain(run_id)


def _wait_for(job_id: str, poll: float = 2.0) -> str:
    """Block until a job reaches a final state. Returns that state, or 'missing'."""
    while True:
        with LOCK:
            job = JOBS.get(job_id)
            status = job.get("status") if job else "missing"
        if status in {"completed", "failed", "canceled", "missing"}:
            return status
        time.sleep(poll)


def _autotrain_watch(run_id: str) -> None:
    """After training, score the new adapter on each chosen benchmark, one at a time."""
    status = _wait_for(run_id)
    with LOCK:
        pipeline = json.loads(json.dumps(JOBS.get(run_id, {}).get("autotrain") or {}))
    if status != "completed":
        _set_pipeline(run_id, stage="stopped", message="Training ended as " + status + ", so no benchmarks were run.")
        return
    record = json.loads((RUNS / run_id / "run.json").read_text(encoding="utf-8"))
    _set_pipeline(run_id, stage="benchmarks", message="Training finished. Running benchmarks.")
    for benchmark in pipeline.get("benchmarks", []):
        _update_result(run_id, benchmark, status="running")
        try:
            created = create_evaluation(EvaluationRequest(benchmark=benchmark, model=record["model"], runtime="mlx", adapter_path=record["adapter_path"], max_samples=pipeline.get("max_samples", 200)))
        except HTTPException as exc:
            _update_result(run_id, benchmark, status="failed", error=str(exc.detail))
            continue
        if isinstance(created, JSONResponse):
            _update_result(run_id, benchmark, status="failed", error="Missing dependencies. Install them, then run AutoTrain again.")
            continue
        _update_result(run_id, benchmark, id=created["id"])
        final = _wait_for(created["id"], poll=3.0)
        fields: dict[str, Any] = {"status": final}
        result_path = EVALUATIONS / created["id"] / "evaluation.json"
        if final == "completed" and result_path.exists():
            evaluation = json.loads(result_path.read_text(encoding="utf-8"))
            for key in ("score", "ci95_low", "ci95_high", "correct", "total", "errors", "unparsed"):
                fields[key] = evaluation.get(key)
        _update_result(run_id, benchmark, **fields)
    _set_pipeline(run_id, stage="done", message="AutoTrain finished. Scores are in the results list.")


@app.post("/api/autotrain")
def autotrain(body: AutoTrainRequest) -> Any:
    benchmarks = list(dict.fromkeys(body.benchmarks))
    if not benchmarks:
        raise HTTPException(400, "Choose at least one benchmark for AutoTrain.")
    unknown = [item for item in benchmarks if item not in SUPPORTED_BENCHMARKS]
    if unknown:
        raise HTTPException(400, "Unknown benchmark: " + ", ".join(unknown) + ".")
    if body.train.compute_target != "local":
        raise HTTPException(400, "AutoTrain currently runs on this Mac with MLX. Choose This Mac as the compute target.")
    if any(item.startswith("swebench_") for item in benchmarks):
        raise HTTPException(400, "SWE-bench requires a separate repository test environment and is unavailable in Forge's native benchmark runner.")
    started = train(body.train)
    if isinstance(started, JSONResponse):
        return started
    run_id = started["id"]
    pipeline = {"stage": "training", "message": "Training is running. Benchmarks start when it finishes.", "benchmarks": benchmarks, "max_samples": body.max_samples, "results": []}
    with LOCK:
        JOBS[run_id]["autotrain"] = pipeline
    _save_autotrain(run_id)
    threading.Thread(target=_autotrain_watch, args=(run_id,), name="forge-autotrain-" + run_id, daemon=True).start()
    return {"id": run_id, "status": started.get("status", "queued"), "autotrain": pipeline}


def _job_timing(item: dict[str, Any], now_epoch: float | None = None) -> tuple[int | None, int | None]:
    """(elapsed_seconds, eta_seconds) for a job, from its start time.

    ETA assumes the current progress rate holds. It is None when progress
    is 0 or 100+, the start time is unknown, or the job looks stale (over
    a day old, e.g. a record left behind by a previous server run).
    """
    try:
        progress = float(item.get("progress"))
    except (TypeError, ValueError):
        progress = None
    start = item.get("started_epoch")
    if start is None:
        for key in ("started_at", "created_at"):
            raw = item.get(key)
            if isinstance(raw, str) and raw:
                try:
                    start = time.mktime(time.strptime(raw, "%Y-%m-%d %H:%M:%S"))
                    break
                except ValueError:
                    continue
    if start is None:
        return None, None
    now_epoch = time.time() if now_epoch is None else now_epoch
    elapsed = max(0, int(now_epoch - float(start)))
    if progress is None or progress <= 0 or progress >= 100 or elapsed > 86400:
        return elapsed, None
    return elapsed, int(elapsed * (100 - progress) / progress)


def _with_job_timing(item: dict[str, Any]) -> dict[str, Any]:
    """Copy of a job record with elapsed/eta fields for active jobs."""
    timed = dict(item)
    if timed.get("status") in {"queued", "running", "paused", "canceling"}:
        elapsed, eta = _job_timing(timed)
        timed["elapsed_seconds"] = elapsed
        timed["eta_seconds"] = eta
    else:
        timed["elapsed_seconds"] = None
        timed["eta_seconds"] = None
    return timed


@app.get("/api/jobs")
def jobs() -> dict[str, Any]:
    with LOCK:
        items = list(JOBS.values())
        known = {item.get("id") for item in items}
        for record_path in RUNS.glob("*/run.json"):
            try:
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if record.get("id") not in known:
                    record.setdefault("kind", "training")
                    record.setdefault("logs", [])
                    items.append(record)
            except Exception:
                pass
        for record_path in EXPORTS.glob("*/export.json"):
            try:
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if record.get("id") not in known:
                    record.setdefault("kind", "export")
                    record.setdefault("logs", [])
                    items.append(record)
            except Exception:
                pass
        for record_path in EVALUATIONS.glob("*/evaluation.json"):
            try:
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if record.get("id") not in known:
                    record.setdefault("kind", "evaluation")
                    record.setdefault("logs", [])
                    items.append(record)
            except Exception:
                pass
        return {"jobs": sorted((_with_job_timing(item) for item in items), key=lambda item: item.get("started_at", item.get("created_at", "")), reverse=True)}

@app.post("/api/evaluations")
def create_evaluation(body: EvaluationRequest) -> dict[str, Any]:
    if body.benchmark.startswith("swebench_"):
        raise HTTPException(400, "SWE-bench requires a separate repository test environment and is not part of Forge's native benchmark runner.")
    if body.benchmark not in SUPPORTED_BENCHMARKS:
        raise HTTPException(400, "Choose a supported benchmark. See GET /api/benchmarks.")
    if body.runtime not in ENGINES:
        raise HTTPException(400, "Choose one of: " + ", ".join(ENGINES) + ".")
    if body.runtime in REMOTE_ENGINES:
        if body.runtime == "openai_compatible" and not body.endpoint:
            raise HTTPException(400, "Add an endpoint URL in connection settings first.")
        try:
            validate_endpoint(body.endpoint or DEFAULT_OLLAMA)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    else:
        _local_ready(body.runtime)
        _local_adapter(body.adapter_path, body.runtime)
    needs = deps.check("benchmark_datasets")
    if not needs["ready"]:
        return dependency_response("benchmark_datasets", needs)
    if body.benchmark == "chartqa" and body.runtime == "mlx":
        needs = deps.check("mlx_vision")
        if not needs["ready"]:
            return dependency_response("mlx_vision", needs)
    eval_id = uuid.uuid4().hex[:12]
    folder = EVALUATIONS / eval_id
    folder.mkdir(parents=True)
    meta = {"id": eval_id, "kind": "evaluation", "benchmark": body.benchmark, "model": body.model, "runtime": body.runtime, "adapter_path": body.adapter_path if body.runtime in {"mlx", "transformers"} else None, "max_samples": body.max_samples, "max_new_tokens": body.max_new_tokens, "cost_limit": body.cost_limit, "status": "queued", "progress": 0, "step": 0, "iterations": body.max_samples, "created_at": now(), "logs": []}
    (folder / "evaluation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with LOCK:
        JOBS[eval_id] = meta
    request_data = {"id": eval_id, "benchmark": body.benchmark, "model": body.model, "runtime": body.runtime, "adapter_path": (str(_local_adapter(body.adapter_path, body.runtime)) if body.adapter_path else None) if body.runtime in {"mlx", "transformers"} else None, "endpoint": body.endpoint, "api_key": body.api_key, "max_samples": body.max_samples, "cost_limit": body.cost_limit, "max_new_tokens": body.max_new_tokens, "output": str(folder / "evaluation.json")}
    start_job(eval_id, [sys.executable, str(ROOT / "benchmark_eval.py")], input_data=json.dumps(request_data))
    return {"id": eval_id, "status": "queued"}


@app.post("/api/evaluations/suite")
def create_evaluation_suite(body: EvaluationSuiteRequest) -> Any:
    """Queue a sequential multi-benchmark run, reusing one runtime/model adapter."""
    benchmarks = list(dict.fromkeys(body.benchmarks))
    if not benchmarks:
        raise HTTPException(400, "Choose at least one benchmark.")
    unknown = [key for key in benchmarks if key not in SUPPORTED_BENCHMARKS]
    if unknown:
        raise HTTPException(400, "Unknown benchmark: " + ", ".join(unknown) + ".")
    if any(key.startswith("swebench_") for key in benchmarks):
        raise HTTPException(400, "SWE-bench requires a separate repository test environment and is not supported by the native benchmark runner.")

    if body.runtime not in ENGINES:
        raise HTTPException(400, "Choose one of: " + ", ".join(ENGINES) + ".")
    if body.runtime in REMOTE_ENGINES:
        if body.runtime == "openai_compatible" and not body.endpoint:
            raise HTTPException(400, "Add an endpoint URL in connection settings first.")
        try:
            validate_endpoint(body.endpoint or DEFAULT_OLLAMA)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    else:
        _local_ready(body.runtime)
        _local_adapter(body.adapter_path, body.runtime)

    needs = deps.check("benchmark_datasets")
    if not needs["ready"]:
        return dependency_response("benchmark_datasets", needs)
    if "chartqa" in benchmarks:
        if body.runtime == "mlx":
            needs = deps.check("mlx_vision")
            if not needs["ready"]:
                return dependency_response("mlx_vision", needs)

    eval_id = uuid.uuid4().hex[:12]
    folder = EVALUATIONS / eval_id
    folder.mkdir(parents=True)
    meta = {
        "id": eval_id, "kind": "evaluation", "benchmark": "suite",
        "benchmarks": benchmarks, "model": body.model, "runtime": body.runtime,
        "adapter_path": body.adapter_path if body.runtime in {"mlx", "transformers"} else None,
        "max_samples": body.max_samples, "max_new_tokens": body.max_new_tokens,
        "status": "queued", "progress": 0, "step": 0,
        "iterations": len(benchmarks), "created_at": now(), "logs": [],
    }
    (folder / "evaluation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with LOCK:
        JOBS[eval_id] = meta
    request_data = {
        "id": eval_id, "benchmark": "suite", "benchmarks": benchmarks,
        "model": body.model, "runtime": body.runtime,
        "adapter_path": (str(_local_adapter(body.adapter_path, body.runtime)) if body.adapter_path else None)
            if body.runtime in {"mlx", "transformers"} else None,
        "endpoint": body.endpoint, "api_key": body.api_key,
        "max_samples": body.max_samples, "max_new_tokens": body.max_new_tokens,
        "output": str(folder / "evaluation.json"),
    }
    start_job(eval_id, [sys.executable, str(ROOT / "benchmark_eval.py")], input_data=json.dumps(request_data))
    return {"id": eval_id, "status": "queued", "benchmarks": benchmarks}


def _evaluation_record(eval_id: str) -> dict[str, Any]:
    path = EVALUATIONS / safe_id(eval_id) / "evaluation.json"
    if not path.exists():
        raise HTTPException(404, "Evaluation not found: " + eval_id)
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluation_predictions(eval_id: str) -> list[dict[str, Any]]:
    path = EVALUATIONS / safe_id(eval_id) / "predictions.jsonl"
    if not path.exists():
        raise HTTPException(404, "No item-level predictions were saved for evaluation " + eval_id + ". Run it again with this version of Forge.")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


@app.get("/api/evaluations/compare")
def compare_evaluations(a: str, b: str) -> dict[str, Any]:
    """Paired item-by-item comparison of two saved evaluations of the same benchmark.

    Use it to answer "did fine-tuning help?": evaluate the base model and the
    adapter on the same benchmark, then compare. Items are matched by index,
    and McNemar's exact test says whether the difference is larger than noise.
    """
    first, second = _evaluation_record(a), _evaluation_record(b)
    if first.get("benchmark") == "suite" or second.get("benchmark") == "suite":
        raise HTTPException(400, "Paired comparison is available for individual benchmark runs. Compare each benchmark separately.")
    if first.get("benchmark") != second.get("benchmark"):
        raise HTTPException(400, "Compare two evaluations of the same benchmark.")
    if first.get("max_samples") != second.get("max_samples"):
        raise HTTPException(400, "Compare evaluations run with the same sample count, so they score the same items.")
    try:
        stats = compare_predictions(_evaluation_predictions(a), _evaluation_predictions(b))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    def summary(record: dict[str, Any]) -> dict[str, Any]:
        return {"id": record.get("id"), "model": record.get("model"), "runtime": record.get("runtime"),
                "adapter_path": record.get("adapter_path"), "score": record.get("score"),
                "ci95_low": record.get("ci95_low"), "ci95_high": record.get("ci95_high"),
                "correct": record.get("correct"), "total": record.get("total")}

    return {"benchmark": first.get("benchmark"), "a": summary(first), "b": summary(second), "comparison": stats}


@app.get("/api/metrics")
def metrics(job_id: str | None = None) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    host_memory_percent = round(vm.used * 100 / vm.total, 1) if vm.total else 0.0
    result: dict[str, Any] = {"host_cpu_percent": psutil.cpu_percent(interval=0.15), "host_memory_used": vm.used, "host_memory_total": vm.total, "host_memory_percent": host_memory_percent, "accelerator": "Apple Metal" if platform.system() == "Darwin" and platform.machine() == "arm64" else "CPU", "gpu": "Utilization unavailable from local MLX runtime"}
    active = None
    if job_id:
        with LOCK:
            active = dict(JOBS.get(safe_id(job_id), {}))
        pid = active.get("pid")
        if pid and active.get("status") in {"running", "paused", "canceling"}:
            try:
                with LOCK:
                    proc = PROCESS_SAMPLERS.get(pid)
                    if proc is None:
                        proc = psutil.Process(pid)
                        PROCESS_SAMPLERS[pid] = proc
                result["process_cpu_percent"] = proc.cpu_percent(interval=0)
                result["process_memory"] = proc.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                result["process_cpu_percent"] = None
                result["process_memory"] = None
        if active.get("peak_memory"):
            result["gpu_memory"] = active["peak_memory"] + " peak"
        if active.get("compute_target") == "ssh_cuda" and active.get("remote_host"):
            try:
                remote = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", active["remote_host"], "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4)
                values = remote.stdout.strip().splitlines()[0].split(",") if remote.returncode == 0 and remote.stdout.strip() else []
                if len(values) >= 4:
                    result["accelerator"] = values[0].strip()
                    result["gpu"] = values[1].strip() + "% utilization"
                    result["gpu_memory"] = values[2].strip() + " / " + values[3].strip() + " MB"
            except (subprocess.TimeoutExpired, OSError, IndexError):
                result["gpu"] = "Remote telemetry unavailable"
    with LOCK:
        METRIC_HISTORY.append({"host_cpu_percent": result["host_cpu_percent"], "process_cpu_percent": result.get("process_cpu_percent"), "timestamp": time.time()})
        result["history"] = list(METRIC_HISTORY)
    return result

class JobControlRequest(BaseModel):
    action: str

@app.post("/api/jobs/{job_id}/control")
def control_job(job_id: str, body: JobControlRequest) -> dict[str, str]:
    job_id = safe_id(job_id)
    if body.action not in {"pause", "resume", "cancel"}:
        raise HTTPException(400, "Choose pause, resume, or cancel.")
    with LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found or not active in this server session.")
        process = PROCESSES.get(job_id)
        status = job.get("status")
        if body.action == "cancel":
            if status not in {"queued", "running", "paused", "canceling"}:
                raise HTTPException(409, "Only queued or active jobs can be canceled.")
            job["cancel_requested"] = True
            job["status"] = "canceling" if process else "canceled"
        elif body.action == "pause":
            if status != "running" or not process:
                raise HTTPException(409, "Only a running job can be paused.")
            job["status"] = "paused"
        else:
            if status != "paused" or not process:
                raise HTTPException(409, "Only a paused job can be resumed.")
            job["status"] = "running"
        next_status = job["status"]
        remote_pid = job.get("remote_pid") if job.get("compute_target") == "ssh_cuda" else None
        remote_host = job.get("remote_host")
    if process and body.action in {"pause", "resume", "cancel"}:
        sig = {"pause": signal.SIGSTOP, "resume": signal.SIGCONT, "cancel": signal.SIGTERM}[body.action] if platform.system() != "Windows" else None
        if remote_pid and remote_host and sig is not None:
            signal_name = {"pause": "STOP", "resume": "CONT", "cancel": "TERM"}[body.action]
            try:
                remote_command = ("kill -CONT " + str(remote_pid) + "; " if body.action == "cancel" else "") + "kill -" + signal_name + " " + str(remote_pid)
                remote_signal = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", remote_host, remote_command], capture_output=True, text=True, timeout=7)
                if remote_signal.returncode:
                    raise RuntimeError(tail_error(remote_signal.stderr or remote_signal.stdout))
            except (subprocess.TimeoutExpired, OSError, RuntimeError) as exc:
                with LOCK:
                    job["status"] = status
                    if body.action == "cancel":
                        job.pop("cancel_requested", None)
                raise HTTPException(502, "Could not signal the remote training process: " + str(exc)) from exc
        elif sig is not None:
            try:
                if body.action == "cancel":
                    os.killpg(process.pid, signal.SIGCONT)  # wake a paused process so it can handle SIGTERM
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
    if body.action == "cancel" and not process:
        with LOCK:
            job["ended_at"] = now()
            if job.get("kind") in {"training", "evaluation"}:
                record_path = (RUNS / job_id / "run.json") if job.get("kind") == "training" else (EVALUATIONS / job_id / "evaluation.json")
                if record_path.exists():
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                    record.update(status="canceled", ended_at=job["ended_at"])
                    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return {"id": job_id, "status": next_status}

@app.post("/api/compute/ssh-test")
def ssh_test(body: SSHTestRequest) -> dict[str, str]:
    if not re.fullmatch(SSH_HOST_RE, body.host):
        raise HTTPException(400, "Enter an SSH host or alias such as root@gpu.example.com.")
    if not shutil.which("ssh"):
        raise HTTPException(503, "OpenSSH is not available on this Mac.")
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", body.host, "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"], capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise HTTPException(502, tail_error(result.stderr or result.stdout))
    return {"host": body.host, "gpu": result.stdout.strip() or "SSH connected; nvidia-smi returned no GPU."}

@app.post("/api/compute/ssh-setup")
def ssh_setup(body: SSHSetupRequest) -> dict[str, str]:
    if not re.fullmatch(SSH_HOST_RE, body.host):
        raise HTTPException(400, "Enter an SSH host or alias such as root@gpu.example.com.")
    if not re.fullmatch(r"/[A-Za-z0-9_./-]{1,180}", body.remote_directory) or ".." in Path(body.remote_directory).parts:
        raise HTTPException(400, "Remote directory must be an absolute path without parent-directory segments.")
    if not shutil.which("ssh"):
        raise HTTPException(503, "OpenSSH is not available on this Mac.")
    work = shlex.quote(body.remote_directory)
    env = work + "/.venv"
    command = "nvidia-smi >/dev/null && mkdir -p " + work + " && python3 -m venv --system-site-packages " + shlex.quote(env) + " && " + shlex.quote(env + "/bin/python") + " -m pip install --upgrade pip transformers datasets peft accelerate"
    try:
        result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", body.host, command], capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Remote setup timed out while preparing the Python environment.") from exc
    if result.returncode:
        raise HTTPException(502, tail_error(result.stderr or result.stdout))
    return {"host": body.host, "python": env + "/bin/python", "status": "ready", "detail": (result.stdout or "CUDA worker environment is ready.")[-1500:]}

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job_id = safe_id(job_id)
    with LOCK:
        if job_id in JOBS:
            return _with_job_timing(JOBS[job_id])
    meta = RUNS / job_id / "run.json"
    if meta.exists():
        return _with_job_timing(json.loads(meta.read_text(encoding="utf-8")))
    evaluation = EVALUATIONS / job_id / "evaluation.json"
    if evaluation.exists():
        return _with_job_timing(json.loads(evaluation.read_text(encoding="utf-8")))
    raise HTTPException(404, "Job not found.")

ADAPTER_WEIGHT_FILES = {
    "mlx": ("adapters.safetensors",),
    "transformers": ("adapter_model.safetensors", "adapter_model.bin"),
}


def _local_adapter(adapter_path: str | None, runtime: str | None = None) -> Path | None:
    """Resolve an adapter folder under RUNS, checking it matches the runtime's format.

    An MLX adapter cannot load in Transformers and a PEFT adapter cannot load in
    MLX. Catching that here gives a clear message instead of a crash in the worker.
    """
    if not adapter_path:
        return None
    adapter = Path(adapter_path).expanduser().resolve()
    if not adapter.is_relative_to(RUNS.resolve()) or not adapter.exists():
        raise HTTPException(400, "Adapter path must be a Forge run output.")
    if runtime in ADAPTER_WEIGHT_FILES and not any((adapter / name).is_file() for name in ADAPTER_WEIGHT_FILES[runtime]):
        if runtime == "mlx":
            raise HTTPException(400, "This adapter was not trained with MLX (no adapters.safetensors). Use the Transformers engine, which loads PEFT adapters from SSH CUDA runs.")
        raise HTTPException(400, "This adapter is an MLX adapter. Use the MLX engine, or train with the SSH CUDA target to get a PEFT adapter.")
    return adapter

def _local_ready(runtime: str) -> None:
    if runtime == "mlx":
        metal, message = cached_metal_status()
        if not metal:
            raise HTTPException(503, message)
    elif runtime == "transformers":
        ready, message = transformers_status()
        if not ready:
            raise HTTPException(503, message)
    else:
        raise HTTPException(400, "Choose one of: " + ", ".join(ENGINES) + ".")

@app.post("/api/chat")
def chat(body: ChatRequest) -> dict[str, Any]:
    if body.runtime not in ENGINES:
        raise HTTPException(400, "Choose one of: " + ", ".join(ENGINES) + ".")
    if body.runtime in REMOTE_ENGINES:
        messages = ([{"role": "system", "content": body.system}] if body.system else []) + [{"role": "user", "content": body.message}]
        try:
            engine = remote_engine(body.runtime, body.endpoint, body.model, body.api_key)
            text = engine.generate(messages, max_tokens=body.max_tokens, temperature=body.temperature, top_p=body.top_p, repetition_penalty=body.repetition_penalty, image=body.image, reasoning_effort=body.reasoning_effort)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except EngineError as exc:
            raise HTTPException(502, str(exc)) from exc
        thinking, answer = split_thinking(text)
        return {"response": text, "thinking": thinking, "answer": answer, "model": body.model, "runtime": body.runtime}
    _local_ready(body.runtime)
    adapter = _local_adapter(body.adapter_path, body.runtime)
    request_data = {"runtime": body.runtime, "model": body.model, "message": body.message, "system": body.system, "image": body.image, "adapter_path": str(adapter) if adapter else None, "max_tokens": body.max_tokens, "temperature": body.temperature, "top_p": body.top_p, "repetition_penalty": body.repetition_penalty, "reasoning_effort": body.reasoning_effort}
    helper = ROOT / "local_chat.py"
    try:
        result = subprocess.run([sys.executable, str(helper)], input=json.dumps(request_data), text=True, capture_output=True, timeout=900)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Inference timed out after 15 minutes.") from exc
    if result.returncode:
        raise HTTPException(502, tail_error(result.stderr or result.stdout))
    try:
        payload = json.loads(result.stdout.strip().splitlines()[-1])
    except Exception as exc:
        raise HTTPException(502, "Model runtime returned an unreadable response.") from exc
    thinking, answer = split_thinking(payload.get("response", ""))
    return {**payload, "thinking": thinking, "answer": answer}


@app.post("/api/chat/stream")
def chat_stream(body: ChatRequest) -> StreamingResponse:
    """Stream chat tokens as server-sent events.

    Each event is {"delta": "<next text>"}; the final event is
    {"done": true, "thinking": "...", "answer": "...", "response": "..."}.
    The UI splits <think> blocks live, so thinking appears in its own pane
    while it streams and the answer appears once </think> arrives.
    """
    if body.runtime not in ENGINES:
        raise HTTPException(400, "Choose one of: " + ", ".join(ENGINES) + ".")

    def events():
        full = ""
        reasoning_control = None
        try:
            if body.runtime in REMOTE_ENGINES:
                messages = ([{"role": "system", "content": body.system}] if body.system else []) + [{"role": "user", "content": body.message}]
                engine = remote_engine(body.runtime, body.endpoint, body.model, body.api_key)
                for delta in engine.generate_stream(messages, max_tokens=body.max_tokens, temperature=body.temperature, top_p=body.top_p, repetition_penalty=body.repetition_penalty, image=body.image, reasoning_effort=body.reasoning_effort):
                    if delta:
                        full += delta
                        yield "data: " + json.dumps({"delta": delta}, ensure_ascii=False) + "\n\n"
            else:
                _local_ready(body.runtime)
                adapter = _local_adapter(body.adapter_path, body.runtime)
                request_data = {"runtime": body.runtime, "model": body.model, "message": body.message, "system": body.system, "image": body.image, "adapter_path": str(adapter) if adapter else None, "max_tokens": body.max_tokens, "temperature": body.temperature, "top_p": body.top_p, "repetition_penalty": body.repetition_penalty, "reasoning_effort": body.reasoning_effort}
                # Read the helper's stdout line by line so tokens reach
                # the browser as they are generated, not after the run ends.
                # stderr goes to a temp file, not a pipe: a pipe that is
                # never drained blocks the helper once it fills (64 KB),
                # which would hang the stream. stdout is read with a
                # deadline, because a plain for-loop over stdout has no
                # timeout at all and a hung helper would never reach wait.
                err_file = tempfile.TemporaryFile(mode="w+")
                proc = subprocess.Popen([sys.executable, str(ROOT / "local_chat_stream.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_file, text=True)
                try:
                    try:
                        proc.stdin.write(json.dumps(request_data))
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass  # the worker exited early; its stderr explains why

                    deadline = time.monotonic() + 900
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            proc.kill()
                            raise HTTPException(504, "Inference timed out after 15 minutes.")
                        ready, _, _ = select.select([proc.stdout], [], [], min(remaining, 5))
                        if not ready:
                            if proc.poll() is not None:
                                break
                            continue
                        line = proc.stdout.readline()
                        if not line:
                            break
                        try:
                            chunk = json.loads(line)
                        except Exception:
                            continue
                        if chunk.get("reasoning_control"):
                            reasoning_control = chunk["reasoning_control"]
                        if chunk.get("delta"):
                            full += chunk["delta"]
                            yield "data: " + json.dumps({"delta": chunk["delta"]}, ensure_ascii=False) + "\n\n"
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    raise HTTPException(504, "Inference timed out after 15 minutes.")
                finally:
                    # Runs when the stream ends, errors, or the client disconnects
                    # (GeneratorExit). Without this a model could keep running after the user stopped it.
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                    err_file.seek(0)
                    err_text = err_file.read()
                    err_file.close()
                if proc.returncode:
                    raise HTTPException(502, tail_error(err_text))
        except HTTPException as exc:
            yield "data: " + json.dumps({"error": exc.detail}, ensure_ascii=False) + "\n\n"
            return
        except (ValueError, EngineError) as exc:
            yield "data: " + json.dumps({"error": str(exc)}, ensure_ascii=False) + "\n\n"
            return
        thinking, answer = split_thinking(full)
        yield "data: " + json.dumps({"done": True, "thinking": thinking, "answer": answer, "response": full, "reasoning_control": reasoning_control}, ensure_ascii=False) + "\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")

@app.get("/api/engines")
def engines() -> dict[str, Any]:
    metal, metal_message = cached_metal_status()
    tf_ready, tf_message = transformers_status()
    catalog = [
        {"id": "mlx", "name": "MLX (this Mac)", "where": "local", "ready": metal, "message": metal_message},
        {"id": "transformers", "name": "Transformers + PyTorch (CUDA, MPS or CPU)", "where": "local", "ready": tf_ready, "message": tf_message},
        {"id": "ollama", "name": "Ollama (local server)", "where": "local server", "ready": None, "message": "Test the connection to confirm Ollama is running at " + DEFAULT_OLLAMA + "."},
        {"id": "openai_compatible", "name": "OpenAI-compatible endpoint", "where": "cloud or self-hosted", "ready": None, "message": "Add an endpoint and test the connection."},
    ]
    return {"engines": catalog}

@app.post("/api/cloud/test")
def cloud_test(body: CloudTestRequest) -> dict[str, Any]:
    if body.runtime not in REMOTE_ENGINES:
        raise HTTPException(400, "Connection tests are for Ollama or OpenAI-compatible endpoints.")
    if body.runtime == "openai_compatible" and not body.endpoint:
        raise HTTPException(400, "Enter an endpoint URL first.")
    try:
        result = test_connection(body.runtime, body.endpoint, body.model, body.api_key, body.check_reply)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except EngineError as exc:
        raise HTTPException(502, str(exc)) from exc
    return result

@app.post("/api/export")
def export_model(body: ExportRequest) -> dict[str, Any]:
    metal, message = cached_metal_status()
    if not metal:
        raise HTTPException(503, message)
    if body.format not in {"mlx", "gguf", "huggingface", "ternary"}:
        raise HTTPException(400, "Choose MLX, GGUF, Hugging Face, or Forge Ternary export.")
    adapter = _local_adapter(body.adapter_path, "mlx")
    run_record = adapter.parent / "run.json"
    if run_record.exists():
        run = json.loads(run_record.read_text(encoding="utf-8"))
        if run.get("compute_target", "local") != "local":
            raise HTTPException(400, "This adapter came from remote CUDA training (a PEFT adapter). Fusing and GGUF export need a local MLX adapter.")
        if run.get("model") and run["model"] != body.model:
            raise HTTPException(400, "This adapter was trained on " + run["model"] + ". Export it with that base model, not " + body.model + ".")
    if body.format == "huggingface" and not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", body.repo_id or ""):
        raise HTTPException(400, "Enter a Hugging Face repository as account/model.")
    if body.format == "ternary":
        if body.ternary_group_size not in {64, 128, 256}:
            raise HTTPException(400, "Ternary group size must be 64, 128, or 256.")
        if not 0.25 <= body.ternary_threshold <= 1.5:
            raise HTTPException(400, "Ternary threshold must be between 0.25 and 1.5.")
        needs = deps.check("mlx_training")
        if not needs["ready"]:
            return dependency_response("mlx_training", needs)
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", body.output_name).strip("-.")[:90] or "forge-export"
    export_id = uuid.uuid4().hex[:12]
    destination = MODELS / (name + "-" + export_id)
    env = os.environ.copy()
    if body.format == "ternary":
        command = [
            sys.executable, str(ROOT / "ternary_export.py"),
            "--model", body.model,
            "--adapter-path", str(adapter),
            "--save-path", str(destination),
            "--group-size", str(body.ternary_group_size),
            "--threshold", str(body.ternary_threshold),
        ]
        if body.ternary_preserve_embeddings:
            command.append("--preserve-embeddings")
        if not body.ternary_preserve_vision:
            command.append("--quantize-vision")
    else:
        command = [sys.executable, "-m", "mlx_lm", "fuse", "--model", body.model, "--adapter-path", str(adapter), "--save-path", str(destination)]
        if body.format == "gguf":
            command += ["--export-gguf", "--gguf-path", str(MODELS / (name + "-" + export_id + ".gguf"))]
        elif body.format == "huggingface":
            command += ["--upload-repo", body.repo_id]
            if body.hf_token:
                env["HF_TOKEN"] = body.hf_token
    export_dir = EXPORTS / export_id
    export_dir.mkdir(parents=True)
    export_record = {
        "id": export_id, "kind": "export", "format": body.format, "model": body.model,
        "status": "queued", "progress": 0, "output": str(destination), "logs": [],
        "ternary_group_size": body.ternary_group_size if body.format == "ternary" else None,
        "ternary_threshold": body.ternary_threshold if body.format == "ternary" else None,
        "created_at": now(),
    }
    (export_dir / "export.json").write_text(json.dumps(export_record, indent=2), encoding="utf-8")
    with LOCK:
        JOBS[export_id] = dict(export_record)
    start_job(export_id, command, env)
    return {"id": export_id, "status": "queued", "output": str(destination), "format": body.format}

if (ROOT / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=ROOT / "assets"), name="assets")


#!/usr/bin/env python3
"""Forge local web harness. Model files and jobs stay on this machine."""
from __future__ import annotations
import importlib.util, json, os, platform, re, select, shlex, shutil, signal, subprocess, sys, tarfile, tempfile, threading, time, uuid, urllib.error, urllib.parse, urllib.request, io, zipfile
import inspect
from collections import deque
from functools import wraps
from pathlib import Path
from typing import Any
import psutil
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from bench_scoring import compare_predictions
from cpt_data import write_cpt_jsonl_stream, write_cpt_split_streams
from fmt_init import FMT_MAX_LEARNING_RATE, MODEL_SUPPORT_FILES
from mic import prepare_mic_corpus
from dataset_ingest import (
    DOCUMENT_EXTENSIONS, SUPPORTED_UPLOAD_SUFFIXES, arrow_dicts,
    csv_dicts as ingest_csv_dicts, dataset_suffix, document_text,
    json_rows, normalize_training_row, open_dataset_text,
)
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
FORGE_VERSION = "0.9.0"
app = FastAPI(title="Forge — Persistent internal engine", version=FORGE_VERSION, telemetry={"logs": False})
SERVER_INSTANCE_ID = uuid.uuid4().hex
LOCK = threading.RLock()
JOBS: dict[str, dict[str, Any]] = {}
PROCESSES: dict[str, subprocess.Popen[str]] = {}
JOB_THREADS: dict[str, set[threading.Thread]] = {}
RESETTING = False
INFLIGHT_STARTS = 0
PROCESS_SAMPLERS: dict[int, psutil.Process] = {}
METRIC_HISTORY: deque[dict[str, Any]] = deque(maxlen=90)
DEFAULT_MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"
VISION_PROJECTS = DATA / "vision_projects"
VISION_PROJECTS.mkdir(parents=True, exist_ok=True)
_STATUS = {"time": 0.0, "value": None}

def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _enter_start() -> None:
    global INFLIGHT_STARTS
    with LOCK:
        if RESETTING:
            raise HTTPException(503, "Forge is resetting. Reload the page and try again.")
        INFLIGHT_STARTS += 1


def _leave_start() -> None:
    global INFLIGHT_STARTS
    with LOCK:
        INFLIGHT_STARTS = max(0, INFLIGHT_STARTS - 1)


def fresh_start_guard(function):
    """Keep a reload reset from racing a new job or dataset upload."""
    if inspect.iscoroutinefunction(function):
        @wraps(function)
        async def async_wrapper(*args, **kwargs):
            _enter_start()
            try:
                return await function(*args, **kwargs)
            finally:
                _leave_start()
        return async_wrapper

    @wraps(function)
    def wrapper(*args, **kwargs):
        _enter_start()
        try:
            return function(*args, **kwargs)
        finally:
            _leave_start()
    return wrapper


def _mark_background_job_failed_locked(job_id: str, message: str) -> None:
    """Record a worker failure while LOCK is held, including its durable job record."""
    job = JOBS.get(job_id)
    if job is not None and job.get("status") in {"queued", "running", "paused", "canceling"}:
        ended = now()
        job["status"] = "failed"
        job["error"] = message
        job["ended_at"] = ended
        job.setdefault("logs", []).append({"time": ended, "text": message})
        record_path = _job_record_path(job)
        if record_path is not None and record_path.is_file():
            try:
                record = json.loads(record_path.read_text(encoding="utf-8"))
                record.update(status="failed", error=message, ended_at=ended)
                record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
            except (OSError, json.JSONDecodeError):
                pass
    if job_id.startswith("download:"):
        model_id = job_id[len("download:"):]
        download = DOWNLOADS.get(model_id)
        if download is not None and download.get("status") == "downloading":
            download["status"] = "failed"
            download["error"] = message
            download["updated_at"] = now()


def _start_job_thread(job_id: str, target: Any, name: str, args: tuple[Any, ...] = ()) -> None:
    """Start and track a worker; never leave a phantom queued job if startup fails."""
    holder: dict[str, threading.Thread] = {}

    def remove_thread(thread: threading.Thread) -> None:
        threads = JOB_THREADS.get(job_id)
        if threads and thread in threads:
            threads.discard(thread)
            if not threads:
                JOB_THREADS.pop(job_id, None)

    def run() -> None:
        try:
            target(*args)
        except Exception as exc:
            with LOCK:
                _mark_background_job_failed_locked(job_id, "Background worker failed: " + str(exc))
        finally:
            thread = holder.get("thread")
            if thread is not None:
                with LOCK:
                    remove_thread(thread)
                    if job_id.startswith("download:"):
                        model_id = job_id[len("download:"):]
                        download = DOWNLOADS.get(model_id)
                        if download and download.get("status") == "canceled":
                            DOWNLOADS.pop(model_id, None)

    thread = threading.Thread(target=run, name=name, daemon=True)
    holder["thread"] = thread
    with LOCK:
        JOB_THREADS.setdefault(job_id, set()).add(thread)
    try:
        thread.start()
    except Exception as exc:
        message = "Could not start background worker: " + str(exc)
        with LOCK:
            remove_thread(thread)
            _mark_background_job_failed_locked(job_id, message)
        raise HTTPException(503, message) from exc

def _job_record_path(job: dict[str, Any]) -> Path | None:
    job_id = str(job.get("id") or "")
    kind = job.get("kind")
    if not job_id:
        return None
    if kind == "training":
        return RUNS / job_id / "run.json"
    if kind == "evaluation":
        return EVALUATIONS / job_id / "evaluation.json"
    if kind == "export":
        return EXPORTS / job_id / "export.json"
    return None


def _persist_job_runtime(job_id: str) -> None:
    with LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        record_path = _job_record_path(job)
        if record_path is None or not record_path.is_file():
            return
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
            for key in ("pid", "pid_create_time", "remote_pid", "remote_host"):
                if key in job:
                    record[key] = job[key]
            record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        except (OSError, json.JSONDecodeError):
            pass


def _verified_persisted_pid(job: dict[str, Any]) -> int | None:
    pid = job.get("pid")
    created = job.get("pid_create_time")
    if not isinstance(pid, int) or not isinstance(created, (int, float)):
        return None
    try:
        process = psutil.Process(pid)
        if abs(process.create_time() - float(created)) > 1.0:
            return None
        return pid
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None


def _load_active_job_records() -> None:
    sources = ((RUNS, "run.json", "training"),
               (EVALUATIONS, "evaluation.json", "evaluation"),
               (EXPORTS, "export.json", "export"))
    with LOCK:
        known = set(JOBS)
    for folder, filename, kind in sources:
        for record_path in folder.glob("*/" + filename):
            try:
                record = json.loads(record_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            job_id = record.get("id")
            if (not isinstance(job_id, str) or job_id in known
                    or record.get("status") not in {"queued", "running", "paused", "canceling"}):
                continue
            record.setdefault("kind", kind)
            record.setdefault("logs", [])
            with LOCK:
                if job_id not in JOBS:
                    JOBS[job_id] = record
                    known.add(job_id)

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
    profile_match = re.search(r"FORGE_MEMORY_PROFILE\s+(\{.*\})", line)
    if profile_match:
        try:
            job["memory_profile"] = json.loads(profile_match.group(1))
        except json.JSONDecodeError:
            pass
    memory_match = re.search(r"FORGE_MEMORY_GUARD\s+(\{.*\})", line)
    if memory_match:
        try:
            snapshot = json.loads(memory_match.group(1))
            job["memory_guard"] = snapshot
            job["memory_reserve_gb"] = snapshot.get("reserve_gb", 4.0)
            job["memory_limit_gb"] = snapshot.get("mlx_limit_gb")
            job["memory_pressure"] = snapshot.get("pressure", "normal")
        except json.JSONDecodeError:
            pass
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
            if any(str(m.get("role", "")).lower() == "assistant" for m in messages) and think_stats([row])["unclosed_think"]:
                raise ValueError("Example " + str(i) + ": assistant turn has an unclosed or mismatched <think>/<thinking> block. "
                                 "Every opening reasoning tag must have its matching closing tag.")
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
                             learning_rate: float, from_scratch: bool = False) -> str | None:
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
    if from_scratch:
        # FMT starts from random weights, so the cap that protects a pretrained
        # model from forgetting does not apply; a higher ceiling does.
        if learning_rate > FMT_MAX_LEARNING_RATE:
            return "FMT trains from random weights and needs a learning rate of at most 0.01."
        return None
    if fine_tune_type == "full" and learning_rate > 0.00005:
        return ("CPT full fine-tuning needs a low learning rate (at most 0.00005) "
                "to avoid catastrophic forgetting. Use a lower rate, or LoRA/DoRA.")
    return None


def _build_fmt_scratch_model(kernel: str, scratch_dir: Path, seed: int) -> None:
    """Create a randomly initialised model folder from a kernel's architecture (FMT).

    Runs in a child process so the model's memory is released when initialisation ends.
    Raises RuntimeError with a one-line reason on any failure.
    """
    script = Path(__file__).resolve().parent / "fmt_init.py"
    command = [sys.executable, str(script), kernel, str(scratch_dir), "--seed", str(seed)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("model initialisation timed out") from exc
    except OSError as exc:
        raise RuntimeError("could not start the initialiser: " + str(exc)) from exc
    if result.returncode != 0:
        lines = (result.stderr or result.stdout or "").strip().splitlines()
        raise RuntimeError(lines[-1] if lines else "initialiser exited with code " + str(result.returncode))


def _safetensors_keys(path: Path) -> set[str] | None:
    """Tensor names from a safetensors header, read without loading any weights."""
    try:
        total = path.stat().st_size
        with path.open("rb") as handle:
            size = int.from_bytes(handle.read(8), "little")
            if size <= 0 or size > total - 8 or size > 100_000_000:
                return None  # not a safetensors file
            header = json.loads(handle.read(size))
    except (OSError, ValueError):
        return None
    if not isinstance(header, dict):
        return None
    return {name for name in header if name != "__metadata__"}


def _finalize_fmt_model(job: dict[str, Any], adapter_dir: Path) -> None:
    """Publish a finished FMT run as a standalone model folder.

    Full fine-tuning saves every weight to adapters.safetensors, so that file becomes
    model.safetensors beside the scratch config and tokenizer. A failure is logged and never
    raised: the trained weights stay in the run folder either way.
    """
    scratch = Path(str(job.get("scratch_model_path") or ""))
    weights = adapter_dir / "adapters.safetensors"
    target = adapter_dir.parent / "model"
    try:
        if not weights.is_file() or not (scratch / "config.json").is_file():
            raise OSError("the trained weights or the scratch model folder are missing")
        # Full fine-tuning saves trainable_parameters(). A partial file would publish a model
        # that silently loads with missing tensors, so every tensor must be present.
        expected = _safetensors_keys(scratch / "model.safetensors")
        produced = _safetensors_keys(weights)
        if expected is None or produced is None or produced != expected:
            raise OSError("the trained weights do not match the model (%s of %s tensors)"
                          % (len(produced or ()), len(expected or ())))
        target.mkdir(parents=True, exist_ok=True)
        for name in MODEL_SUPPORT_FILES:
            if (scratch / name).is_file():
                shutil.copy2(scratch / name, target / name)
        if (scratch / "zeither_kernel.json").is_file():
            shutil.copy2(scratch / "zeither_kernel.json", target / "zeither_kernel.json")
        destination = target / "model.safetensors"
        destination.unlink(missing_ok=True)
        try:
            os.link(weights, destination)
        except OSError:
            shutil.copy2(weights, destination)
    except OSError as exc:
        job["logs"].append({"time": now(), "text": "Could not publish the FMT model folder: " + str(exc)})
        return
    job["fmt_model_path"] = str(target)
    label = "MIC" if job.get("training_method") == "mic" else "FMT"
    job["logs"].append({"time": now(), "text": label + " model folder saved: " + str(target)})


def _stream_jsonl_rows(train_file: Path):
    """Read normalized dataset rows one at a time; never load a whole corpus into RAM."""
    with train_file.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("Invalid stored dataset JSON on line " + str(line_number) + ".") from exc
            if not isinstance(row, dict):
                raise ValueError("Stored dataset rows must be JSON objects.")
            yield row


def dataset_format_for(dataset_dir: Path) -> str | None:
    meta = dataset_dir / "dataset.json"
    if meta.exists():
        try:
            value = json.loads(meta.read_text(encoding="utf-8")).get("format")
            if value:
                return value
        except Exception:
            pass
    train_file = dataset_dir / "train.jsonl"
    if not train_file.exists():
        return None
    try:
        kind = None
        for row in _stream_jsonl_rows(train_file):
            row_kind = validate_rows([row])[0]
            if kind is None:
                kind = row_kind
            elif row_kind != kind:
                return None
        return kind
    except Exception:
        return None


def think_stats_for(dataset_dir: Path) -> dict[str, int]:
    """Use upload-time counters when available; otherwise scan one JSONL row at a time."""
    keys = ("think_rows", "think_blocks", "unclosed_think", "reasoning_rows",
            "reasoning_blocks", "reasoning_answer_rows")
    zeros = {key: 0 for key in keys}
    meta = dataset_dir / "dataset.json"
    if meta.exists():
        try:
            record = json.loads(meta.read_text(encoding="utf-8"))
            if all(key in record for key in ("think_rows", "think_blocks", "reasoning_rows",
                                               "reasoning_blocks", "reasoning_answer_rows")):
                return {key: int(record.get(key, 0) or 0) for key in keys}
        except (OSError, ValueError, TypeError):
            pass
    train_file = dataset_dir / "train.jsonl"
    if not train_file.exists():
        return zeros
    totals = dict(zeros)
    try:
        for row in _stream_jsonl_rows(train_file):
            stats = think_stats([row])
            for key in keys:
                totals[key] += stats[key]
    except Exception:
        return zeros
    return totals


def vision_stats_for(dataset_dir: Path) -> dict[str, int]:
    """Use upload-time counters when available; otherwise stream one row at a time."""
    keys = ("vision_rows", "image_refs", "url_images", "local_images")
    zeros = {key: 0 for key in keys}
    meta = dataset_dir / "dataset.json"
    if meta.exists():
        try:
            record = json.loads(meta.read_text(encoding="utf-8"))
            if all(key in record for key in keys):
                return {key: int(record.get(key, 0) or 0) for key in keys}
        except (OSError, ValueError, TypeError):
            pass
    train_file = dataset_dir / "train.jsonl"
    if not train_file.exists():
        return zeros
    totals = dict(zeros)
    try:
        for row in _stream_jsonl_rows(train_file):
            stats = vision_stats([row])
            for key in keys:
                totals[key] += stats[key]
    except Exception:
        return zeros
    return totals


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
_MODEL_INDEX_FILES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
MINISTRAL3_MLX_CHECKPOINTS = {
    "mistralai/Ministral-3-3B-Base-2512": "mlx-community/Ministral-3-3B-Base-2512-bf16",
}


def _local_model_dir_is_complete(path: Path) -> bool:
    """Return true only when a model folder has usable, non-empty weight files.

    A config/tokenizer-only Hugging Face snapshot is not a model. For sharded
    checkpoints, every shard referenced by the index must exist and be non-empty.
    This prevents partial snapshots from being selected as ready-to-train models.
    """
    if not path.is_dir():
        return False
    try:
        files = [p for p in path.iterdir() if p.is_file() and p.stat().st_size > 0]
    except OSError:
        return False
    weights = [p for p in files if p.suffix.lower() in _MODEL_FILE_SUFFIXES]
    if not weights:
        return False
    has_config = (path / "config.json").is_file() or (path / "adapter_config.json").is_file()
    if not has_config and not any(p.suffix.lower() == ".gguf" for p in weights):
        return False
    for index_name in _MODEL_INDEX_FILES:
        index_path = path / index_name
        if not index_path.is_file():
            continue
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index.get("weight_map") if isinstance(index, dict) else None
            shards = set(weight_map.values()) if isinstance(weight_map, dict) else set()
            if not shards:
                return False
            for shard in shards:
                shard_path = (path / str(shard)).resolve()
                root = path.resolve()
                if (shard_path != root and root not in shard_path.parents) or not shard_path.is_file() or shard_path.stat().st_size <= 0:
                    return False
        except (OSError, ValueError, TypeError):
            return False
    # Numbered shard files without an index cannot be loaded reliably.
    if any(re.search(r"-\d{5}-of-\d{5}\.(?:safetensors|bin)$", p.name) for p in weights):
        if not any((path / name).is_file() for name in _MODEL_INDEX_FILES):
            return False
    return True


def _read_model_config(model: str) -> dict[str, Any]:
    """Read config.json from a local path or any cached HF snapshot, even if partial."""
    candidates: list[Path] = []
    local = Path(str(model or "")).expanduser()
    if local.is_dir():
        candidates.append(local)
    else:
        resolved = _resolve_cached_model_path(str(model or ""))
        if resolved is not None:
            candidates.append(resolved)
        if str(model or "").count("/") == 1 and not str(model).startswith("/"):
            encoded = "models--" + str(model).replace("/", "--")
            snapshots = hub_cache_root() / encoded / "snapshots"
            if snapshots.is_dir():
                candidates.extend(sorted((p for p in snapshots.iterdir() if p.is_dir()),
                                         key=lambda p: p.stat().st_mtime, reverse=True))
    for folder in candidates:
        try:
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            if isinstance(config, dict):
                return config
        except (OSError, ValueError):
            continue
    return {}


def _is_ministral3_model(model: str, config: dict[str, Any] | None = None) -> bool:
    config = config or _read_model_config(model)
    architectures = config.get("architectures") or []
    if isinstance(architectures, str):
        architectures = [architectures]
    text_config = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    return (
        str(model or "").lower().find("ministral-3") >= 0
        or str(config.get("model_type", "")).lower() == "mistral3"
        or str(text_config.get("model_type", "")).lower() == "mistral3"
        or any("Mistral3ForConditionalGeneration" in str(name) for name in architectures)
    )


def _resolve_mlx_vlm_model(model: str) -> str:
    """Use the published MLX-native conversion for Ministral 3 when the HF source is PyTorch."""
    value = str(model or "").strip()
    if value in MINISTRAL3_MLX_CHECKPOINTS:
        return MINISTRAL3_MLX_CHECKPOINTS[value]
    if value.startswith("mlx-community/") and "ministral-3-" in value.lower():
        return value
    if Path(value).expanduser().is_dir():
        raise ValueError(
            "This Ministral 3 folder is a Transformers/PyTorch checkpoint. "
            "Forge's local MLX-VLM trainer needs an MLX-converted checkpoint. "
            "Select the official MLX Community BF16 conversion or the original supported Hub model ID."
        )
    raise ValueError(
        "Forge detected the Ministral 3 architecture, but does not yet have a verified MLX conversion "
        "mapping for this checkpoint. Use a compatible MLX Community Ministral 3 checkpoint."
    )


def cache_model_details() -> list[dict[str, Any]]:
    """Every model Forge can actually use, with cache status.

    A Hub repository counts as cached only when at least one snapshot has
    non-empty weights and all shards referenced by its index are present.
    Config-only and interrupted snapshots remain visible to cleanup, not training.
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
            snapshots = entry / "snapshots"
            complete = snapshots.is_dir() and any(
                _local_model_dir_is_complete(snapshot)
                for snapshot in snapshots.iterdir() if snapshot.is_dir()
            )
            details.append({
                "id": model_id, "source": "hub", "path": str(entry),
                "size_bytes": _dir_size_unique(entry), "files": files,
                "complete": complete, "pinned": model_id in pins,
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


def _local_model_search_roots() -> list[Path]:
    """Standard local checkpoint locations, plus paths explicitly configured by the user."""
    home = Path.home()
    candidates = [
        MODELS, hub_cache_root(), home / "Models", home / "models", home / "model",
        home / ".cache" / "lm-studio" / "models",
        home / ".lmstudio" / "models",
        home / "Library" / "Application Support" / "LM Studio" / "models",
    ]
    configured = os.environ.get("FORGE_MODEL_SEARCH_PATHS", "")
    candidates.extend(Path(item).expanduser() for item in configured.split(os.pathsep) if item.strip())
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            key = str(resolved)
            if key not in seen and resolved.is_dir():
                seen.add(key)
                unique.append(resolved)
        except OSError:
            continue
    return unique


def discover_local_checkpoint_dirs() -> list[dict[str, Any]]:
    """Find complete model checkpoints in common local folders without scanning the whole disk."""
    found: dict[str, dict[str, Any]] = {}
    visited: set[str] = set()
    for root in _local_model_search_roots():
        # HF snapshots are indexed by cache_model_details and need their repo IDs,
        # not the internal snapshots directory names.
        if root == hub_cache_root().expanduser().resolve():
            for detail in cache_model_details():
                if detail.get("complete"):
                    path = _resolve_cached_model_path(detail["id"])
                    if path:
                        key = str(path.resolve())
                        found[key] = {
                            "id": detail["id"], "name": detail["id"], "path": key,
                            "source": "Hugging Face cache", "format": "MLX/Transformers checkpoint",
                            "kind": "checkpoint", "size_bytes": detail.get("size_bytes", 0),
                            "usable_for": ["training", "export", "inference"],
                        }
            continue
        for current, dirs, files in os.walk(root, followlinks=False):
            folder = Path(current)
            try:
                relative_depth = len(folder.relative_to(root).parts)
            except ValueError:
                dirs[:] = []
                continue
            dirs[:] = [name for name in dirs if not name.startswith(".") and name not in {"node_modules", ".git", "__pycache__", "blobs"}]
            if relative_depth > 4:
                dirs[:] = []
                continue
            if _local_model_dir_is_complete(folder):
                try:
                    resolved = folder.resolve()
                    key = str(resolved)
                    if key not in visited:
                        visited.add(key)
                        name = folder.name
                        is_gguf = any(p.suffix.lower() == ".gguf" for p in folder.iterdir() if p.is_file())
                        found[key] = {
                            "id": key, "name": name, "path": key,
                            "source": "Forge model folder" if resolved.is_relative_to(MODELS.resolve()) else str(root),
                            "format": "GGUF" if is_gguf else "MLX/Transformers checkpoint",
                            "kind": "checkpoint", "size_bytes": _dir_size_unique(folder),
                            "usable_for": ["inference"] if is_gguf else ["training", "export", "inference"],
                        }
                except (OSError, ValueError):
                    pass
                # A checkpoint folder is a leaf for discovery; don't list nested shards as models.
                dirs[:] = []
    return sorted(found.values(), key=lambda item: item["name"].casefold())


def discover_ollama_models() -> tuple[list[dict[str, Any]], str | None]:
    """Read locally installed Ollama tags through its documented local HTTP API."""
    request = urllib.request.Request("http://127.0.0.1:11434/api/tags", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=1.5) as response:
            payload = json.loads(response.read(1_000_000).decode("utf-8"))
        models = payload.get("models", []) if isinstance(payload, dict) else []
        return ([{
            "id": str(item.get("name") or item.get("model") or ""),
            "name": str(item.get("name") or item.get("model") or ""),
            "path": None, "source": "Ollama", "format": "Ollama model",
            "kind": "runtime", "size_bytes": int(item.get("size") or 0),
            "usable_for": ["inference"],
        } for item in models if isinstance(item, dict) and (item.get("name") or item.get("model"))], None)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, UnicodeDecodeError) as exc:
        return [], "Ollama is not reachable at 127.0.0.1:11434 (" + str(exc) + ")."


def discover_lm_studio_models() -> tuple[list[dict[str, Any]], str | None]:
    """Read models exposed by a running LM Studio local server."""
    request = urllib.request.Request("http://127.0.0.1:1234/v1/models", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=1.5) as response:
            payload = json.loads(response.read(1_000_000).decode("utf-8"))
        models = payload.get("data", []) if isinstance(payload, dict) else []
        return ([{
            "id": str(item.get("id") or ""), "name": str(item.get("id") or ""),
            "path": None, "source": "LM Studio", "format": "Local server model",
            "kind": "runtime", "size_bytes": 0, "usable_for": ["inference"],
        } for item in models if isinstance(item, dict) and item.get("id")], None)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, UnicodeDecodeError) as exc:
        return [], "LM Studio server is not reachable at 127.0.0.1:1234 (" + str(exc) + ")."


def discover_local_models() -> dict[str, Any]:
    checkpoints = discover_local_checkpoint_dirs()
    ollama, ollama_error = discover_ollama_models()
    lmstudio, lmstudio_error = discover_lm_studio_models()
    return {
        "models": checkpoints + ollama + lmstudio,
        "counts": {
            "checkpoints": len(checkpoints), "ollama": len(ollama), "lm_studio": len(lmstudio),
        },
        "runtime_status": {"ollama": "connected" if ollama else "unavailable", "lm_studio": "connected" if lmstudio else "unavailable"},
        "warnings": [message for message in (ollama_error, lmstudio_error) if message],
        "search_roots": [str(path) for path in _local_model_search_roots()],
    }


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
    if not model_id or model_id.startswith("/") or ".." in model_id.split("/") or model_id.count("/") > 1:
        return None
    for detail in cache_model_details():
        if detail["id"] == model_id:
            root = hub_cache_root() if detail["source"] == "hub" else MODELS
            path = Path(detail["path"]).resolve()
            if path == root.resolve() or root.resolve() in path.parents:
                return path, detail
    return None



def _resolve_cached_model_path(model_id: str) -> Path | None:
    """Resolve a completed cache entry to the actual loadable snapshot directory."""
    resolved = _resolve_cache_model(model_id)
    if resolved is None:
        return None
    cache_path, detail = resolved
    if detail.get("source") != "hub":
        return cache_path if _local_model_dir_is_complete(cache_path) else None

    snapshots = cache_path / "snapshots"
    if not snapshots.is_dir():
        return None
    candidates: list[Path] = []
    ref = cache_path / "refs" / "main"
    try:
        commit = ref.read_text(encoding="utf-8").strip()
    except OSError:
        commit = ""
    if commit and re.fullmatch(r"[A-Za-z0-9._-]{1,128}", commit):
        candidates.append(snapshots / commit)
    candidates.extend(sorted(
        (path for path in snapshots.iterdir() if path.is_dir() and path not in candidates),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ))
    root = snapshots.resolve()
    for candidate in candidates:
        try:
            path = candidate.resolve()
            if path != root and root not in path.parents:
                continue
            if _local_model_dir_is_complete(path):
                return path
        except OSError:
            continue
    return None


def _resolve_model_argument(model: str) -> str:
    """Prefer an already-downloaded model path; leave uncached Hub IDs unchanged."""
    value = str(model or "").strip()
    cached = _resolve_cached_model_path(value)
    if cached is not None:
        return str(cached)
    local = Path(value).expanduser()
    try:
        if local.is_dir():
            return str(local.resolve())
    except OSError:
        pass
    return value

_PARAMETER_COUNT_KEYS = ("base_parameters", "adapter_parameters", "total_parameters", "parameter_count_source", "parameter_count_error")
_TRAINED_TOKEN_KEYS = ("trained_tokens", "trained_tokens_approximate")


def _finalize_training_parameter_count(job: dict[str, Any], adapter_dir: Path) -> dict[str, Any]:
    """Attach the exact parameter count to a completed training job.

    Counting must never change the run's status: any failure leaves an
    explained unknown in place of a count, and an unexpected error is
    caught here so a completed run is never re-marked failed.
    """
    try:
        counts = count_model_parameters(job.get("model", ""), adapter_dir, job.get("fine_tune_type"), hub_cache_root(), MODELS)
    except Exception as exc:
        counts = {"base_parameters": None, "adapter_parameters": None, "total_parameters": None,
                  "parameter_count_source": None, "parameter_count_error": "Parameter counting failed: " + str(exc)}
    for key in _PARAMETER_COUNT_KEYS:
        job[key] = counts.get(key)
    try:
        summary = count_summary(counts, job.get("fine_tune_type"))
    except Exception:
        summary = "Parameter count unavailable."
    job["logs"].append({"time": now(), "text": summary})
    return counts


def start_job(job_id: str, command: list[str], env: dict[str, str] | None = None, input_data: str | None = None) -> None:
    def work() -> None:
        with LOCK:
            if JOBS[job_id].get("cancel_requested"):
                return
            JOBS[job_id]["status"] = "running"
            JOBS[job_id]["started_at"] = now()
            JOBS[job_id]["started_epoch"] = time.time()
            label = "benchmark evaluation" if JOBS[job_id].get("kind") == "evaluation" else "MLX process"
            JOBS[job_id]["logs"].append({"time": now(), "text": "Starting " + label + "…"})
        try:
            launch_command = command
            launch_env = dict(env or os.environ.copy())
            with LOCK:
                current_job = JOBS[job_id]
                local_training = current_job.get("kind") == "training" and current_job.get("compute_target") == "local"
            if local_training:
                # All local MLX training runs through the RAM governor. It starts
                # before the trainer imports/loads the model, so the allocator
                # ceiling is active during model loading as well as training.
                launch_command = [sys.executable, str(ROOT / "memory_guard.py"), "--", *command[1:]]
                launch_env["FORGE_MEMORY_RESERVE_GB"] = "4"
                launch_env["FORGE_MEMORY_GUARD_INTERVAL"] = "2"
                with LOCK:
                    JOBS[job_id]["memory_guard_enabled"] = True
                    JOBS[job_id]["memory_reserve_gb"] = 4.0
                    JOBS[job_id]["memory_cap_strategy"] = "dynamic MLX allocation ceiling with a 4 GB host reserve"
            process = subprocess.Popen(launch_command, cwd=ROOT, env=launch_env, stdin=subprocess.PIPE if input_data is not None else None, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1, start_new_session=True)
            with LOCK:
                PROCESSES[job_id] = process
                JOBS[job_id]["pid"] = process.pid
                try:
                    JOBS[job_id]["pid_create_time"] = psutil.Process(process.pid).create_time()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    JOBS[job_id].pop("pid_create_time", None)
                if JOBS[job_id].get("cancel_requested"):
                    os.killpg(process.pid, signal.SIGTERM)
            _persist_job_runtime(job_id)
            assert process.stdout is not None
            if process.stdin is not None:
                try:
                    process.stdin.write(input_data or "")
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            for raw in process.stdout:
                line = raw.rstrip()
                if not line:
                    continue
                with LOCK:
                    job = JOBS[job_id]
                    job["logs"].append({"time": now(), "text": line[-900:]})
                    job["logs"] = job["logs"][-500:]
                    _apply_line(job, line)
            code = process.wait()
            if code == 0:
                with LOCK:
                    completed_job = dict(JOBS[job_id])
                if completed_job.get("kind") == "export" and completed_job.get("format") in {"ternary", "ternary_mlx"}:
                    try:
                        from ternary_quant import verify_ternary_artifact
                        ternary_output = Path(completed_job.get("output", ""))
                        if completed_job.get("format") == "ternary_mlx":
                            ternary_output = ternary_output / "Ternary"
                        verification = verify_ternary_artifact(ternary_output)
                        with LOCK:
                            JOBS[job_id]["ternary_verification"] = verification
                            JOBS[job_id]["logs"].append({"time": now(), "text": "Ternary artifact verified: " + str(verification["quantized_matrices"]) + " matrices · " + str(verification["quantized_parameters"]) + " quantized parameters."})
                    except Exception as exc:
                        code = 1
                        with LOCK:
                            JOBS[job_id]["error"] = "Ternary artifact verification failed: " + str(exc)
                            JOBS[job_id]["logs"].append({"time": now(), "text": JOBS[job_id]["error"]})
                if code == 0 and completed_job.get("kind") == "export":
                    export_format = str(completed_job.get("format") or "mlx")
                    metadata_target = completed_job.get("working_output") if export_format == "huggingface" else completed_job.get("output")
                    if export_format == "ternary_mlx" and metadata_target:
                        metadata_target = str(Path(metadata_target) / "MLX")
                    try:
                        from model_metadata import apply_export_metadata, publish_to_hub

                        if not metadata_target:
                            raise RuntimeError("Forge could not resolve the completed export for metadata finalization.")
                        with LOCK:
                            JOBS[job_id]["progress"] = 94
                            JOBS[job_id]["current_stage"] = "Applying model identity and export metadata"
                            JOBS[job_id]["logs"].append({"time": now(), "text": "Writing model card, Forge metadata, and export identity."})
                        metadata_result = apply_export_metadata(
                            metadata_target,
                            completed_job.get("model_metadata") or {},
                            source_model=completed_job.get("model"),
                            repo_id=completed_job.get("repo_id"),
                            output_format=export_format,
                            source_type=completed_job.get("source_type") or "base_model",
                        )
                        if completed_job.get("continuum_enabled"):
                            with LOCK:
                                JOBS[job_id]["progress"] = 96
                                JOBS[job_id]["current_stage"] = "Building and verifying Continuum integration"
                                JOBS[job_id]["logs"].append({
                                    "time": now(),
                                    "text": "Packaging the opt-in Continuum protocol and verifying bundle integrity.",
                                })
                            from continuum_export import create_continuum_bundle
                            continuum_result = create_continuum_bundle(
                                metadata_target,
                                output_format=export_format,
                                source_model=str(completed_job.get("model") or "unknown"),
                                model_name=str((completed_job.get("model_metadata") or {}).get("name") or "Continuum model"),
                            )
                            with LOCK:
                                JOBS[job_id]["continuum_verification"] = continuum_result
                                JOBS[job_id]["progress"] = 97
                                JOBS[job_id]["current_stage"] = "Continuum integration verified"
                                JOBS[job_id]["logs"].append({
                                    "time": now(),
                                    "text": "Continuum bundle verified: engine-neutral, opt-in, model files unchanged.",
                                })
                        with LOCK:
                            JOBS[job_id]["metadata_result"] = metadata_result
                            if not completed_job.get("continuum_enabled"):
                                JOBS[job_id]["progress"] = 97
                                JOBS[job_id]["current_stage"] = "Model metadata finalized"
                            JOBS[job_id]["logs"].append({"time": now(), "text": "Model metadata finalized: " + metadata_result["metadata_path"]})
                        if export_format == "huggingface":
                            with LOCK:
                                JOBS[job_id]["progress"] = 98
                                JOBS[job_id]["current_stage"] = "Publishing finalized model to Hugging Face"
                                JOBS[job_id]["logs"].append({"time": now(), "text": "Uploading the finalized model folder and custom model card to Hugging Face."})
                            hub_url = publish_to_hub(
                                metadata_target,
                                str(completed_job.get("repo_id") or ""),
                                token=launch_env.get("HF_TOKEN"),
                            )
                            with LOCK:
                                JOBS[job_id]["published_url"] = hub_url
                                JOBS[job_id]["logs"].append({"time": now(), "text": "Published finalized model: " + hub_url})
                    except Exception as exc:
                        code = 1
                        with LOCK:
                            JOBS[job_id]["error"] = "Model metadata finalization or publishing failed: " + str(exc)
                            JOBS[job_id]["logs"].append({"time": now(), "text": JOBS[job_id]["error"]})
                if code == 0 and completed_job.get("kind") == "export" and completed_job.get("format") in {"gguf", "huggingface"}:
                    working_output = completed_job.get("working_output")
                    if working_output:
                        shutil.rmtree(Path(working_output), ignore_errors=True)
            with LOCK:
                PROCESSES.pop(job_id, None)
                job = JOBS[job_id]
                job["returncode"] = code
                job["ended_at"] = now()
                job["status"] = "canceled" if job.get("cancel_requested") else ("completed" if code == 0 else "failed")
                if code and job["status"] == "failed":
                    job["error"] = tail_error("\n".join(row["text"] for row in job["logs"]))
                elif job["status"] == "completed":
                    job["progress"] = 100
                    if job.get("kind") == "export":
                        job["current_stage"] = "Export complete"
                job["logs"].append({"time": now(), "text": "Process finished with exit code " + str(code)})
                if job.get("kind") == "training" and job["status"] == "completed":
                    adapter_dir = Path(job["adapter_path"]) if job.get("adapter_path") else RUNS / job_id / "adapters"
                    if job.get("from_scratch"):
                        _finalize_fmt_model(job, adapter_dir)
                    _finalize_training_parameter_count(job, adapter_dir)
                    job["logs"] = job["logs"][-500:]
                if job.get("kind") in {"training", "evaluation", "export"}:
                    record_path = (RUNS / job_id / "run.json") if job.get("kind") == "training" else (EVALUATIONS / job_id / "evaluation.json") if job.get("kind") == "evaluation" else (EXPORTS / job_id / "export.json")
                    if record_path.exists():
                        record = json.loads(record_path.read_text(encoding="utf-8"))
                        for key in ("status", "progress", "step", "loss", "val_loss", "current_stage", "ended_at", "error", "ternary_verification", "metadata_result", "continuum_verification", "published_url", *_PARAMETER_COUNT_KEYS, *_TRAINED_TOKEN_KEYS, "memory_guard", "memory_profile", "memory_reserve_gb", "memory_limit_gb", "memory_pressure", "memory_guard_enabled", "memory_cap_strategy"):
                            if key in job:
                                record[key] = job[key]
                        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        except Exception as exc:
            with LOCK:
                JOBS[job_id]["status"] = "failed"
                JOBS[job_id]["error"] = str(exc)
                JOBS[job_id]["ended_at"] = now()
                JOBS[job_id]["logs"].append({"time": now(), "text": "Forge error: " + str(exc)})
                PROCESSES.pop(job_id, None)
                kind = JOBS[job_id].get("kind")
                record_path = (RUNS / job_id / "run.json") if kind == "training" else (EVALUATIONS / job_id / "evaluation.json") if kind == "evaluation" else (EXPORTS / job_id / "export.json") if kind == "export" else None
                if record_path and record_path.exists():
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                    record.update(status="failed", error=str(exc), ended_at=JOBS[job_id]["ended_at"])
                    record.update({key: JOBS[job_id][key] for key in ("progress", "current_stage", "continuum_verification", "metadata_result", "published_url", *_TRAINED_TOKEN_KEYS, "memory_guard", "memory_profile", "memory_reserve_gb", "memory_limit_gb", "memory_pressure", "memory_guard_enabled", "memory_cap_strategy") if key in JOBS[job_id]})
                    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    _start_job_thread(job_id, work, "forge-" + job_id)

def start_remote_job(job_id: str, body: Any, data_dir: Path, run_dir: Path, adapter_dir: Path) -> None:
    def add_log(text: str) -> None:
        with LOCK:
            JOBS[job_id]["logs"].append({"time": now(), "text": text[-900:]})
            JOBS[job_id]["logs"] = JOBS[job_id]["logs"][-500:]
    def run(command: list[str], label: str) -> int:
        add_log(label)
        with LOCK:
            if JOBS[job_id].get("cancel_requested"):
                return 143
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1, start_new_session=True)
        with LOCK:
            PROCESSES[job_id] = process
            JOBS[job_id]["pid"] = process.pid
            try:
                JOBS[job_id]["pid_create_time"] = psutil.Process(process.pid).create_time()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                JOBS[job_id].pop("pid_create_time", None)
            if JOBS[job_id].get("cancel_requested"):
                os.killpg(process.pid, signal.SIGTERM)
        _persist_job_runtime(job_id)
        assert process.stdout is not None
        for raw in process.stdout:
            line = raw.rstrip()
            if line:
                add_log(line)
                remote_pid = re.search(r"FORGE_REMOTE_PID=(\d+)", line)
                if remote_pid:
                    with LOCK:
                        JOBS[job_id]["remote_pid"] = int(remote_pid.group(1))
                    _persist_job_runtime(job_id)
                with LOCK:
                    _apply_line(JOBS[job_id], line)
        code = process.wait()
        with LOCK:
            PROCESSES.pop(job_id, None)
        return code
    def work() -> None:
        host = body.ssh_host
        remote_job = body.remote_directory.rstrip("/") + "/" + job_id
        ssh_opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
        remote_prefix = ["ssh", *ssh_opts, host]
        ssh_script = ROOT / "remote_train.py"
        try:
            with LOCK:
                if JOBS[job_id].get("cancel_requested"):
                    return
                JOBS[job_id]["status"] = "running"
                JOBS[job_id]["started_at"] = now()
                JOBS[job_id]["started_epoch"] = time.time()
            code = run([*remote_prefix, "mkdir -p " + shlex.quote(remote_job)], "Connecting to remote GPU: " + host)
            if code:
                raise RuntimeError("SSH setup failed. Check the host, SSH key, and remote directory.")
            code = run(["scp", *ssh_opts, str(data_dir / "train.jsonl"), str(ssh_script), host + ":" + remote_job + "/"], "Uploading dataset and Forge CUDA worker")
            if code:
                raise RuntimeError("Could not upload the dataset or worker script over SCP.")
            vision_images = data_dir / "images"
            if vision_images.exists():
                # Vision data travels as a tarball so images land next to train.jsonl on the worker.
                with tarfile.open(run_dir / "images.tar.gz", "w:gz") as tar:
                    tar.add(vision_images, arcname="images")
                code = run(["scp", *ssh_opts, str(run_dir / "images.tar.gz"), host + ":" + remote_job + "/"], "Uploading training images")
                if code:
                    raise RuntimeError("Could not upload training images over SCP.")
            remote_adapter = remote_job + "/adapters"
            command = [body.remote_directory.rstrip("/") + "/.venv/bin/python", remote_job + "/remote_train.py", "--model", body.model, "--data", remote_job + "/train.jsonl", "--output-dir", remote_adapter, "--iters", str(body.iterations), "--learning-rate", str(body.learning_rate), "--batch-size", str(body.batch_size)]
            if vision_images.exists():
                command += ["--vision"]
            if body.save_every:
                command += ["--save-every", str(body.save_every)]
            if body.seed is not None:
                command += ["--seed", str(body.seed)]
            if body.max_seq_length:
                command += ["--max-seq-length", str(body.max_seq_length)]
            if body.resume_run_id:
                previous = RUNS / safe_id(body.resume_run_id) / "adapters"
                command += ["--resume-adapter", remote_job + "/resume-adapter"]
                code = run(["scp", *ssh_opts, "-r", str(previous), host + ":" + remote_job + "/resume-adapter"], "Uploading previous PEFT adapter")
                if code:
                    raise RuntimeError("Could not upload the selected adapter checkpoint.")
            remote_command = "echo FORGE_REMOTE_PID=$$; exec " + " ".join(shlex.quote(part) for part in command)
            if vision_images.exists():
                remote_command = "tar -xzf " + shlex.quote(remote_job + "/images.tar.gz") + " -C " + shlex.quote(remote_job) + "; " + remote_command
            code = run([*remote_prefix, remote_command], "Starting LoRA training on the remote CUDA GPU")
            if code:
                raise RuntimeError("Remote training failed. Review the worker logs and remote Python dependencies.")
            adapter_dir.mkdir(parents=True, exist_ok=True)
            code = run(["scp", *ssh_opts, "-r", host + ":" + remote_adapter + "/.", str(adapter_dir) + "/"], "Downloading trained adapter to this Mac")
            if code:
                raise RuntimeError("Training finished, but Forge could not download the adapter. Check SCP access and retry the download.")
            status = "canceled" if JOBS[job_id].get("cancel_requested") else "completed"
        except Exception as exc:
            status = "canceled" if JOBS[job_id].get("cancel_requested") else "failed"
            add_log("Forge remote worker: " + str(exc))
        with LOCK:
            job = JOBS[job_id]
            job["status"] = status
            job["ended_at"] = now()
            if status == "completed":
                job["progress"] = 100
                _finalize_training_parameter_count(job, adapter_dir)
                job["logs"] = job["logs"][-500:]
            else:
                job["error"] = job["logs"][-1]["text"] if job["logs"] else "Remote training failed."
            record_path = run_dir / "run.json"
            if record_path.exists():
                record = json.loads(record_path.read_text(encoding="utf-8"))
                for key in ("status", "progress", "step", "loss", "ended_at", "error", *_PARAMETER_COUNT_KEYS, *_TRAINED_TOKEN_KEYS):
                    if key in job:
                        record[key] = job[key]
                record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    _start_job_thread(job_id, work, "forge-ssh-" + job_id)

def read_dataset_rows(folder: Path) -> list[dict[str, Any]]:
    """All rows of a stored dataset's train.jsonl, in order."""
    return [json.loads(line) for line in (folder / "train.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def dataset_example_count(folder: Path) -> int:
    meta = folder / "dataset.json"
    if meta.exists():
        try:
            return int(json.loads(meta.read_text(encoding="utf-8")).get("examples", 0))
        except (ValueError, TypeError):
            pass
    train_file = folder / "train.jsonl"
    return sum(1 for line in train_file.open("r", encoding="utf-8") if line.strip()) if train_file.exists() else 0


def write_combined_jsonl_stream(source_paths: list[Path], output_path: Path) -> int:
    """Concatenate validated JSONL datasets one row at a time into a run-local file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as out:
        for source_path in source_paths:
            if not source_path.is_file():
                raise ValueError("Training dataset file is missing: " + source_path.name)
            for row in _stream_jsonl_rows(source_path):
                out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                count += 1
    if count == 0:
        raise ValueError("The selected datasets contain no training examples.")
    return count


def plan_training_data(body: "TrainRequest", dataset_dirs: list[Path], is_vision: bool) -> dict[str, Any]:
    """Plan train/validation rows, preserving reasoning and rebalancing only SFT train data.

    Split validation first, then apply bounded reasoning emphasis only to the
    training side. Structured top-level reasoning fields in prompt/completion
    and QA rows are moved into assistant messages in run-specific copies so
    the model's chat template can render them.
    """
    fraction, seed = body.validation_fraction, body.seed
    reasoning_emphasis = getattr(body, "reasoning_emphasis", "preserve")
    max_seq = body.max_seq_length or (CPT_CONTEXT_WINDOW_DEFAULT if body.training_mode == "cpt" else CONTEXT_WINDOW_DEFAULT)
    empty_emphasis = {
        "reasoning_source_rows": 0, "reasoning_added_rows": 0,
        "reasoning_train_rows": 0, "reasoning_train_examples": 0,
        "reasoning_train_percent": 0.0,
    }

    def finish_sft(train_items: list[Any], valid_items: list[Any] | None, train_count: int | None) -> dict[str, Any]:
        balanced, emphasis_stats = apply_reasoning_emphasis(train_items, reasoning_emphasis, seed)
        normalized, normalized_count = normalize_structured_reasoning_rows(balanced)
        return {
            "train": normalized,
            "valid": valid_items,
            "train_count": train_count if normalized_count == 0 and not emphasis_stats["reasoning_added_rows"] else (len(normalized) if valid_items is None else None),
            "force_materialize": normalized_count > 0,
            **emphasis_stats,
        }

    if body.training_mode == "cpt":
        # Most CPT runs do not use a held-out split. Stream those datasets
        # directly into the run-local JSONL instead of retaining every source
        # row and every character chunk in server memory.
        if fraction <= 0:
            return {
                "train": None, "valid": None, "train_count": None,
                "force_materialize": False, "stream_cpt": True,
                "cpt_context_limit": max_seq,
                **empty_emphasis,
            }
        # A held-out split is streamed too: source rows are never held in memory.
        return {
            "train": None, "valid": None, "train_count": None,
            "force_materialize": False, "stream_cpt_split": True,
            "cpt_context_limit": max_seq, "cpt_split": {"fraction": fraction, "seed": seed},
            **empty_emphasis,
        }

    if is_vision:
        pairs: list[tuple[dict[str, Any], Path]] = []
        for folder in dataset_dirs:
            pairs += [(row, folder) for row in read_dataset_rows(folder)]
        if fraction > 0:
            train_pairs, valid_pairs = split_rows(pairs, fraction, seed)
            return finish_sft(train_pairs, valid_pairs, None)
        return finish_sft(pairs, None, len(pairs))

    if len(dataset_dirs) > 1 and fraction == 0 and reasoning_emphasis == "preserve":
        # Multiple uploaded datasets have already been normalized and validated.
        # Keep their default SFT combination streaming so Parquet + JSONL does
        # not expand the entire combined corpus into Python objects at once.
        examples = sum(dataset_example_count(folder) for folder in dataset_dirs)
        stats = {key: 0 for key in ("think_rows", "think_blocks", "unclosed_think",
                                    "reasoning_rows", "reasoning_blocks", "reasoning_answer_rows")}
        for folder in dataset_dirs:
            source_stats = think_stats_for(folder)
            for key in stats:
                stats[key] += source_stats[key]
        return {
            "train": None, "valid": None, "train_count": examples,
            "force_materialize": False, "stream_sft": True,
            "reasoning_source_rows": stats["reasoning_rows"],
            "reasoning_added_rows": 0,
            "reasoning_train_rows": stats["reasoning_rows"],
            "reasoning_train_examples": examples,
            "reasoning_train_percent": round(100 * stats["reasoning_rows"] / max(1, examples), 2),
        }

    if len(dataset_dirs) == 1 and fraction == 0 and reasoning_emphasis == "preserve":
        # Plain single-dataset SFT streams directly unless a completion/QA row
        # carries side-channel reasoning that needs a run-specific chat rewrite.
        stats = think_stats_for(dataset_dirs[0])
        source_format = dataset_format_for(dataset_dirs[0])
        if source_format not in {"completion", "qa"} or stats["reasoning_rows"] == 0:
            examples = dataset_example_count(dataset_dirs[0])
            return {
                "train": None, "valid": None, "train_count": examples,
                "force_materialize": False,
                "reasoning_source_rows": stats["reasoning_rows"],
                "reasoning_added_rows": 0,
                "reasoning_train_rows": stats["reasoning_rows"],
                "reasoning_train_examples": examples,
                "reasoning_train_percent": round(100 * stats["reasoning_rows"] / max(1, examples), 2),
            }
        source_rows = read_dataset_rows(dataset_dirs[0])
        normalized, normalized_count = normalize_structured_reasoning_rows(source_rows)
        if normalized_count:
            return {
                "train": normalized, "valid": None, "train_count": len(normalized),
                "force_materialize": True,
                "reasoning_source_rows": stats["reasoning_rows"],
                "reasoning_added_rows": 0,
                "reasoning_train_rows": stats["reasoning_rows"],
                "reasoning_train_examples": len(normalized),
                "reasoning_train_percent": round(100 * stats["reasoning_rows"] / max(1, len(normalized)), 2),
            }
        examples = dataset_example_count(dataset_dirs[0])
        return {
            "train": None, "valid": None, "train_count": examples,
            "force_materialize": False,
            "reasoning_source_rows": stats["reasoning_rows"],
            "reasoning_added_rows": 0,
            "reasoning_train_rows": stats["reasoning_rows"],
            "reasoning_train_examples": examples,
            "reasoning_train_percent": round(100 * stats["reasoning_rows"] / max(1, examples), 2),
        }

    rows: list[dict[str, Any]] = []
    for folder in dataset_dirs:
        rows += read_dataset_rows(folder)
    if fraction > 0:
        train_rows, valid_rows = split_rows(rows, fraction, seed)
        return finish_sft(train_rows, valid_rows, None)
    return finish_sft(rows, None, len(rows))

def dependency_response(feature: str, needs: dict[str, Any]) -> JSONResponse:
    labels = ", ".join(item["label"] for item in needs.get("missing", [])) or "required tools"
    return JSONResponse(status_code=409, content={"detail": "This needs " + labels + " before it can run.", "feature": feature, "needs": needs})


# Small windows are available for memory-constrained CPT runs; long windows
# can exhaust unified memory.
CONTEXT_WINDOW_OPTIONS = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 200000, 500000, 1000000]
CONTEXT_WINDOW_DEFAULT = 2048
CPT_CONTEXT_WINDOW_DEFAULT = 512
CPT_BATCH_SIZE = 1


class TrainRequest(BaseModel):
    # Empty is valid only for from-scratch training; the route supplies its
    # built-in architecture/tokenizer blueprint in that case.
    model: str = Field(default="", max_length=240)
    dataset_id: str = ""
    dataset_ids: list[str] | None = None
    iterations: int = Field(default=300, ge=1, le=100000)
    learning_rate: float = Field(default=0.0001, gt=0, le=1)
    batch_size: int = Field(default=2, ge=1, le=128)
    fine_tune_type: str = "lora"
    training_mode: str = "sft"
    reasoning_training: bool = False
    reasoning_emphasis: str = "preserve"
    vision_training_enabled: bool = False
    max_seq_length: int | None = Field(default=None)
    save_every: int | None = Field(default=None, ge=1, le=100000)
    from_scratch: bool = False
    training_method: str = "standard"

    @field_validator("reasoning_emphasis")
    @classmethod
    def check_reasoning_emphasis(cls, value: str) -> str:
        if value not in REASONING_EMPHASIS:
            raise ValueError("reasoning_emphasis must be one of: " + ", ".join(REASONING_EMPHASIS))
        return value

    @field_validator("max_seq_length")
    @classmethod
    def check_max_seq_length(cls, value: int | None) -> int | None:
        if value is not None and value not in CONTEXT_WINDOW_OPTIONS:
            raise ValueError(
                "max_seq_length must be one of the offered context windows: "
                + ", ".join(str(option) for option in CONTEXT_WINDOW_OPTIONS)
            )
        return value
    steps_per_report: int = Field(default=10, ge=1, le=1000)
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    num_layers: int | None = Field(default=None, ge=-1, le=128)
    grad_checkpoint: bool = False
    validation_fraction: float = Field(default=0.0, ge=0, le=0.5)
    steps_per_eval: int | None = Field(default=None, ge=1, le=10000)
    resume_run_id: str | None = None
    compute_target: str = "local"
    ssh_host: str | None = None
    remote_directory: str = "/workspace/forge"

class VisionProjectRequest(BaseModel):
    base_model: str = Field(min_length=2, max_length=240)
    vision_encoder: str = Field(min_length=2, max_length=240)
    projector: str = "mlp2x_gelu"
    strategy: str = "projector_then_lora"
    compute_target: str = "local"
    name: str = Field(min_length=1, max_length=80)

    @field_validator("projector")
    @classmethod
    def validate_projector(cls, value: str) -> str:
        if value not in {"mlp2x_gelu", "mlp3x_gelu", "linear"}:
            raise ValueError("Unsupported projector type")
        return value

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, value: str) -> str:
        if value not in {"projector_then_lora", "projector_only", "joint_lora"}:
            raise ValueError("Unsupported vision training strategy")
        return value

    @field_validator("compute_target")
    @classmethod
    def validate_compute_target(cls, value: str) -> str:
        if value not in {"local", "ssh_cuda"}:
            raise ValueError("Compute target must be local or ssh_cuda")
        return value

class ChatRequest(BaseModel):
    model: str = Field(min_length=2, max_length=240)
    message: str = Field(min_length=1, max_length=20000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=40)
    conversation_id: str | None = Field(default=None, max_length=80)
    system: str = Field(default="", max_length=10000)
    image: str | None = Field(default=None, max_length=20000000)
    adapter_path: str | None = None
    runtime: str = "mlx"
    endpoint: str | None = None
    api_key: str | None = None
    max_tokens: int = Field(default=512, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.9, gt=0, le=1)
    repetition_penalty: float = Field(default=1.0, ge=1, le=2)
    reasoning_effort: str = "auto"

    @field_validator("reasoning_effort")
    @classmethod
    def check_reasoning_effort(cls, value: str) -> str:
        if value not in REASONING_EFFORTS:
            raise ValueError("reasoning_effort must be one of: " + ", ".join(REASONING_EFFORTS))
        return value

class ExportRequest(BaseModel):
    model: str = Field(min_length=2, max_length=240)
    source_type: str = "adapter"
    adapter_path: str | None = Field(default=None, max_length=500)
    format: str
    output_name: str = Field(default="forge-export", min_length=1, max_length=100)
    destination_path: str | None = Field(default=None, max_length=1200)
    repo_id: str | None = None
    hf_token: str | None = None
    mlx_quantize: bool = False
    continuum_enabled: bool = False
    ternary_group_size: int = Field(default=128, ge=64, le=256)
    ternary_threshold: float = Field(default=0.7, ge=0.25, le=1.5)
    ternary_threshold_mode: str = "auto"
    ternary_preserve_embeddings: bool = True
    ternary_preserve_vision: bool = True
    model_name: str | None = Field(default=None, max_length=120)
    model_description: str | None = Field(default=None, max_length=3000)
    model_author: str | None = Field(default=None, max_length=120)
    model_version: str | None = Field(default=None, max_length=80)
    model_license: str | None = Field(default=None, max_length=80)
    model_pipeline_tag: str | None = Field(default=None, max_length=80)
    model_tags: str | None = Field(default=None, max_length=2000)
    model_languages: str | None = Field(default=None, max_length=500)
    model_website: str | None = Field(default=None, max_length=500)
    model_system_prompt: str | None = Field(default=None, max_length=12000)
    model_card_notes: str | None = Field(default=None, max_length=12000)

    @field_validator("model_website")
    @classmethod
    def validate_model_website(cls, value: str | None) -> str | None:
        if value and not value.startswith(("https://", "http://")):
            raise ValueError("Project URL must begin with https:// or http://.")
        return value

    @field_validator("source_type")
    @classmethod
    def validate_source_type(cls, value: str) -> str:
        if value not in {"adapter", "base_model"}:
            raise ValueError("Export source must be a trained adapter or a base model.")
        return value

    @field_validator("ternary_threshold_mode")
    @classmethod
    def validate_ternary_threshold_mode(cls, value: str) -> str:
        if value not in {"auto", "fixed"}:
            raise ValueError("Ternary threshold mode must be auto or fixed.")
        return value

class SSHTestRequest(BaseModel):
    host: str = Field(min_length=1, max_length=255)

class SSHSetupRequest(SSHTestRequest):
    remote_directory: str = Field(default="/workspace/forge", min_length=1, max_length=180)

class CloudTestRequest(BaseModel):
    runtime: str = Field(default="openai_compatible")
    endpoint: str | None = Field(default=None, max_length=500)
    api_key: str | None = Field(default=None, max_length=500)
    model: str | None = Field(default=None, max_length=240)
    check_reply: bool = True

class EvaluationRequest(BaseModel):
    benchmark: str
    model: str = Field(min_length=2, max_length=240)
    runtime: str = "mlx"
    export_id: str | None = Field(default=None, max_length=80)
    adapter_path: str | None = None
    endpoint: str | None = None
    api_key: str | None = None
    max_samples: int = Field(default=100, ge=1, le=50000)
    cost_limit: float = Field(default=0.5, ge=0, le=100)
    max_new_tokens: int | None = Field(default=None, ge=16, le=8192)
    reasoning_effort: str = "auto"
    task_ids: list[str] = Field(default_factory=list, max_length=220)
    exclude_mature: bool = True
    offline: bool = False

    @field_validator("reasoning_effort")
    @classmethod
    def validate_reasoning_effort(cls, value: str) -> str:
        if value not in REASONING_EFFORTS:
            raise ValueError("reasoning_effort must be one of: " + ", ".join(REASONING_EFFORTS))
        return value


class EvaluationSuiteRequest(BaseModel):
    benchmarks: list[str] = Field(min_length=1, max_length=20)
    model: str = Field(min_length=2, max_length=240)
    runtime: str = "mlx"
    export_id: str | None = Field(default=None, max_length=80)
    adapter_path: str | None = None
    endpoint: str | None = None
    api_key: str | None = None
    max_samples: int = Field(default=100, ge=1, le=5000)
    max_new_tokens: int | None = Field(default=None, ge=16, le=8192)
    reasoning_effort: str = "auto"

    @field_validator("reasoning_effort")
    @classmethod
    def validate_reasoning_effort(cls, value: str) -> str:
        if value not in REASONING_EFFORTS:
            raise ValueError("reasoning_effort must be one of: " + ", ".join(REASONING_EFFORTS))
        return value

@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "index.html")


GITHUB_REPO = "besmart12349/Forge"
VERSION_FILE = ROOT / ".forge-version"
_UPDATE_LOCK = threading.Lock()

def _github_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "Forge-Updater/1.0", "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            payload = json.loads(response.read(2_000_000).decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(502, "Could not check the Forge repository. Check your internet connection and try again.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(502, "The Forge repository returned an unexpected response.")
    return payload

def _installed_commit() -> str:
    if VERSION_FILE.is_file():
        value = VERSION_FILE.read_text(encoding="utf-8").strip()
        if re.fullmatch(r"[0-9a-f]{40}", value):
            return value
    git_dir = ROOT / ".git"
    if git_dir.exists():
        try:
            result = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=3, check=True)
            value = result.stdout.strip()
            if re.fullmatch(r"[0-9a-f]{40}", value):
                return value
        except (OSError, subprocess.SubprocessError):
            pass
    return "unknown"

@app.get("/api/update/check")
def check_update() -> dict[str, Any]:
    local = _installed_commit()
    remote_data = _github_json("https://api.github.com/repos/" + GITHUB_REPO + "/commits/main")
    remote = str(remote_data.get("sha", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", remote):
        raise HTTPException(502, "Could not verify the latest Forge version.")
    return {
        "current": local,
        "latest": remote,
        "updateAvailable": local != remote,
        "repository": "https://github.com/" + GITHUB_REPO,
        "checkedAt": now(),
        "message": "Update available" if local != remote else "Forge is up to date",
    }

def _install_repository_archive(commit: str) -> None:
    archive_url = "https://codeload.github.com/" + GITHUB_REPO + "/zip/" + commit
    request = urllib.request.Request(archive_url, headers={"User-Agent": "Forge-Updater/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            archive = response.read(80 * 1024 * 1024 + 1)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise HTTPException(502, "Could not download the Forge update.") from exc
    if len(archive) > 80 * 1024 * 1024:
        raise HTTPException(413, "The Forge update archive is too large.")
    try:
        bundle = zipfile.ZipFile(io.BytesIO(archive))
    except zipfile.BadZipFile as exc:
        raise HTTPException(502, "The downloaded Forge update was not a valid ZIP archive.") from exc

    # Only install regular files from the official archive. Keep local datasets,
    # model weights, virtual environments, Git metadata, and user settings untouched.
    excluded = {".git", ".venv", "forge-data", "__pycache__", ".github", "tests"}
    backup = DATA / "update-backups" / time.strftime("%Y%m%d-%H%M%S")
    staging = Path(tempfile.mkdtemp(prefix="forge-update-", dir=str(DATA)))
    try:
        with bundle:
            members = bundle.infolist()
            if not members:
                raise HTTPException(502, "The Forge update archive was empty.")
            root_prefix = members[0].filename.split("/", 1)[0] + "/"
            for member in members:
                name = member.filename
                if not name.startswith(root_prefix) or name.endswith("/"):
                    continue
                relative = name[len(root_prefix):]
                parts = Path(relative).parts
                if not parts or any(part in {"", ".", ".."} for part in parts) or parts[0] in excluded:
                    continue
                if relative.startswith(".forge-version") or ".git" in parts:
                    continue
                mode = (member.external_attr >> 16) & 0o170000
                if mode == 0o120000 or mode not in (0, 0o100000, 0o040000):
                    continue
                # App files at repository root and files inside assets are supported.
                if len(parts) > 1 and parts[0] != "assets":
                    continue
                target = staging.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
        if not (staging / "server.py").is_file() or not (staging / "index.html").is_file():
            raise HTTPException(502, "The update did not contain the required Forge application files.")
        backup.mkdir(parents=True, exist_ok=True)
        for source in staging.iterdir():
            destination = ROOT / source.name
            if destination.exists():
                saved = backup / source.name
                if source.is_dir():
                    shutil.copytree(destination, saved, dirs_exist_ok=True)
                else:
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(destination, saved)
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(source, destination)
        VERSION_FILE.write_text(commit + "\n", encoding="utf-8")
    finally:
        shutil.rmtree(staging, ignore_errors=True)

def _restart_after_update() -> None:
    # Re-exec the same server process so the new Python code is loaded without
    # requiring the user to relaunch Forge manually.
    # Must match run_forge.command and `npm run forge`: forge_app adds the setup
    # routes, so restarting into server:app would silently drop the setup wizard.
    os.execv(sys.executable, [
        sys.executable, "-m", "uvicorn", "forge_app:app",
        "--app-dir", str(ROOT), "--host", "127.0.0.1", "--port", "8765",
    ])

@app.post("/api/update/apply")
def apply_update() -> dict[str, Any]:
    if not _UPDATE_LOCK.acquire(blocking=False):
        raise HTTPException(409, "A Forge update is already in progress.")
    try:
        local = _installed_commit()
        remote_data = _github_json("https://api.github.com/repos/" + GITHUB_REPO + "/commits/main")
        remote = str(remote_data.get("sha", ""))
        if not re.fullmatch(r"[0-9a-f]{40}", remote):
            raise HTTPException(502, "Could not verify the latest Forge version.")
        if local == remote:
            return {"updated": False, "current": local, "message": "Forge is already up to date."}
        _install_repository_archive(remote)
        threading.Timer(1.8, _restart_after_update).start()
        return {"updated": True, "current": remote, "restarting": True, "message": "Update installed. Forge is restarting with the new version."}
    finally:
        _UPDATE_LOCK.release()


@app.post("/api/vision/projects")
def create_vision_project(body: VisionProjectRequest):
    """Persist a VLM conversion plan; this endpoint does not train or alter model weights."""
    model = body.base_model.strip()
    encoder = body.vision_encoder.strip()
    if not model or not encoder:
        raise HTTPException(400, "A base model and vision encoder are required.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", body.name):
        raise HTTPException(400, "Project name must be a simple folder name.")
    project_id = uuid.uuid4().hex[:12]
    project_dir = VISION_PROJECTS / project_id
    project_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "id": project_id,
        "name": body.name,
        "status": "plan_created",
        "base_model": model,
        "vision_encoder": encoder,
        "projector": body.projector,
        "strategy": body.strategy,
        "compute_target": body.compute_target,
        "architecture_requirements": [
            "Inspect the language backbone configuration and embedding dimensions",
            "Implement a model-specific visual-token injection path",
            "Align image features with the language model embedding space",
            "Train the connector on image-text instruction data",
            "Optionally LoRA-adapt supported language layers",
            "Evaluate OCR, visual question answering, charts, and general image understanding",
        ],
        "execution_status": "not_started",
        "execution_note": "This is a saved project plan. Forge does not yet execute arbitrary text-only-to-VLM conversion; a compatible backbone-specific multimodal trainer is required.",
        "created_at": now(),
    }
    (project_dir / "project.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


@app.get("/api/status")
def status() -> dict[str, Any]:
    metal, message = cached_metal_status()
    return {"app": "Forge — Persistent", "version": app.version, "instanceId": SERVER_INSTANCE_ID, "platform": platform.system() + " · " + platform.machine(), "mlxInstalled": importlib.util.find_spec("mlx_lm") is not None, "metalAvailable": metal, "message": message, "dataPath": str(DATA), "modelCount": len(cached_models())}

@app.get("/api/models")
def models() -> dict[str, Any]:
    items = cached_models()
    if DEFAULT_MODEL not in items:
        items.insert(0, DEFAULT_MODEL)
    return {"models": items}


@app.get("/api/local-models")
def local_models() -> dict[str, Any]:
    """Discover usable local checkpoint folders and models exposed by local runtimes."""
    return discover_local_models()


@app.get("/api/cache")
def cache_status() -> dict[str, Any]:
    """Model cache controls: what is cached, where, how big, pinned or not.

    Pinned models are never removed by cleanup. Nothing here deletes a
    model on its own — deletion and cleanup are explicit POST actions.
    """
    details = cache_model_details()
    return {
        "cache_root": str(hub_cache_root()),
        "forge_models_path": str(MODELS),
        "total_bytes": sum(d["size_bytes"] for d in details),
        "models": details,
    }


class CacheAction(BaseModel):
    model_id: str


@app.post("/api/cache/pin")
def cache_pin(body: CacheAction) -> dict[str, Any]:
    resolved = _resolve_cache_model(body.model_id.strip())
    if resolved is None:
        raise HTTPException(404, "That model is not in the Forge cache.")
    pins = load_cache_pins()
    pins.add(body.model_id.strip())
    save_cache_pins(pins)
    return {"pinned": sorted(pins)}


@app.post("/api/cache/unpin")
def cache_unpin(body: CacheAction) -> dict[str, Any]:
    pins = load_cache_pins()
    pins.discard(body.model_id.strip())
    save_cache_pins(pins)
    return {"pinned": sorted(pins)}


@app.post("/api/cache/delete")
def cache_delete(body: CacheAction) -> dict[str, Any]:
    """Delete one cached model, explicitly. Pinned models refuse deletion."""
    resolved = _resolve_cache_model(body.model_id.strip())
    if resolved is None:
        raise HTTPException(404, "That model is not in the Forge cache.")
    path, detail = resolved
    if detail["pinned"]:
        raise HTTPException(409, "Unpin that model before deleting it.")
    shutil.rmtree(path, ignore_errors=True)
    return {"deleted": body.model_id.strip()}


@app.post("/api/cache/cleanup")
def cache_cleanup() -> dict[str, Any]:
    """Remove only incomplete cached models — never a complete model.

    Incomplete means a Hub directory with no snapshot containing a complete
    weight set. Complete models, pinned models, and exported models in
    forge-data/models are left alone.
    """
    removed: list[str] = []
    for detail in cache_model_details():
        if detail["source"] != "hub" or detail["complete"] or detail["pinned"]:
            continue
        path = Path(detail["path"])
        shutil.rmtree(path, ignore_errors=True)
        removed.append(detail["id"])
    return {"removed": removed}


# --- Model downloads with progress -------------------------------------
# Forge downloads models explicitly (Compute page) instead of only
# noticing them after the fact in the cache listing, so the UI can show
# "Model downloading X%" and a download-complete notification. Progress
# state lives in memory only: a server restart clears in-flight entries,
# and the cache listing remains the source of truth for what is cached.

MODEL_ID_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
DOWNLOADS: dict[str, dict[str, Any]] = {}


def download_percent(downloaded: int, total: int | None) -> int:
    if not total or total <= 0 or downloaded <= 0:
        return 0
    return max(0, min(100, round(100 * downloaded / total)))


def _snapshot_download_model(repo_id: str, progress_cb) -> str:
    """Download one HF repo, reporting (downloaded, total, filename).

    Separated from the thread runner so tests can substitute a stub.
    Raises RuntimeError when huggingface_hub is unavailable.
    """
    try:
        from huggingface_hub import HfApi, snapshot_download
        from tqdm import tqdm as _tqdm
    except ImportError as exc:
        raise RuntimeError(
            "Model downloads need huggingface_hub, which comes with the MLX "
            "dependencies. Install them from the Dependencies page first."
        ) from exc
    total_bytes: int | None = None
    try:
        tree = HfApi().list_repo_tree(repo_id, recursive=True)
        sizes = [entry.size for entry in tree if getattr(entry, "size", None)]
        if sizes:
            total_bytes = sum(sizes)
    except Exception:
        total_bytes = None
    downloaded = [0]
    state_lock = threading.Lock()
    # Hugging Face may recreate a tqdm bar when a file is retried or resumed.
    # Count the high-water mark for each file, not every transfer attempt;
    # otherwise retries can make aggregate bytes exceed the repository total.
    file_progress: dict[tuple[str, int | None], int] = {}

    class _ProgressTqdm(_tqdm):
        def __init__(self, *args, **kwargs):
            # Never let the bar disable itself (no TTY on a server) or
            # write to the server logs: progress is reported via callback.
            kwargs["disable"] = False
            kwargs.setdefault("file", io.StringIO())
            super().__init__(*args, **kwargs)
            self._progress_key = (
                str(getattr(self, "desc", "") or ""),
                int(self.total) if self.total is not None else None,
            )

        def update(self, n=1):
            super().update(n)
            current = max(0, int(self.n))
            with state_lock:
                previous = file_progress.get(self._progress_key, 0)
                if current > previous:
                    file_progress[self._progress_key] = current
                    downloaded[0] += current - previous
                    # The repo listing is authoritative for the denominator.
                    if total_bytes:
                        downloaded[0] = min(downloaded[0], total_bytes)
                current_total = downloaded[0]
            progress_cb(current_total, total_bytes, getattr(self, "desc", "") or "")

    snapshot_path = Path(snapshot_download(repo_id, tqdm_class=_ProgressTqdm))
    if not _local_model_dir_is_complete(snapshot_path):
        raise RuntimeError(
            "Hugging Face finished downloading " + repo_id + " but the snapshot has no complete, loadable "
            "weight set. Forge requires non-empty model weights and, for sharded checkpoints, every shard "
            "listed in the safetensors index. Retry the download after checking available disk space and network stability."
        )
    return str(snapshot_path)


def _run_model_download(model_id: str) -> None:
    def report(downloaded: int, total: int | None, current_file: str) -> None:
        with LOCK:
            state = DOWNLOADS.get(model_id)
            if state is None or state["status"] != "downloading":
                raise RuntimeError("Model download canceled during fresh Forge reload.")
            state["downloaded_bytes"] = downloaded
            if total:
                state["total_bytes"] = total
            state["current_file"] = current_file
            state["percent"] = download_percent(downloaded, state["total_bytes"])
            state["updated_at"] = now()

    try:
        _snapshot_download_model(model_id, report)
    except Exception as exc:
        with LOCK:
            state = DOWNLOADS.get(model_id)
            if state is not None and state.get("status") != "canceled":
                state["status"] = "failed"
                state["error"] = str(exc) or exc.__class__.__name__
                state["updated_at"] = now()
        return
    with LOCK:
        state = DOWNLOADS.get(model_id)
        if state is not None:
            if state.get("status") == "canceled":
                return
            state["status"] = "complete"
            state["percent"] = 100
            if state["total_bytes"]:
                state["downloaded_bytes"] = state["total_bytes"]
            state["updated_at"] = now()


def start_model_download(model_id: str) -> dict[str, Any]:
    model_id = (model_id or "").strip()
    if not MODEL_ID_RE.fullmatch(model_id):
        raise HTTPException(400, "Enter a Hugging Face model id like org/model-name.")
    with LOCK:
        existing = DOWNLOADS.get(model_id)
        if existing is not None and existing["status"] == "downloading":
            raise HTTPException(409, "That model is already downloading.")
        if any(thread.is_alive() for thread in JOB_THREADS.get("download:" + model_id, set())):
            raise HTTPException(409, "The previous download is still stopping. Try again shortly.")
        if model_id in cached_models():
            state = {
                "model": model_id, "status": "complete", "downloaded_bytes": 0,
                "total_bytes": None, "percent": 100, "current_file": "",
                "error": "", "started_at": now(), "updated_at": now(),
            }
            DOWNLOADS[model_id] = state
            return dict(state)
        state = {
            "model": model_id, "status": "downloading", "downloaded_bytes": 0,
            "total_bytes": None, "percent": 0, "current_file": "",
            "error": "", "started_at": now(), "updated_at": now(),
        }
        DOWNLOADS[model_id] = state
    _start_job_thread("download:" + model_id, _run_model_download,
                      "forge-download-" + model_id.replace("/", "-"), (model_id,))
    return dict(state)


class DownloadRequest(BaseModel):
    model_id: str


@app.post("/api/models/download")
@fresh_start_guard
def download_model(body: DownloadRequest) -> dict[str, Any]:
    return start_model_download(body.model_id)


@app.get("/api/downloads")
def downloads() -> dict[str, Any]:
    with LOCK:
        items = [dict(state) for state in DOWNLOADS.values()]
    items.sort(key=lambda item: item.get("started_at", ""), reverse=True)
    return {"downloads": items}


@app.get("/api/hub/models")
def hub_models(q: str = "", limit: int = 12) -> dict[str, Any]:
    """Search public Hugging Face model repositories for the model picker."""
    query = q.strip()[:160]
    if len(query) < 2:
        return {"models": []}
    limit = max(1, min(limit, 20))
    url = "https://huggingface.co/api/models?" + urllib.parse.urlencode({
        "search": query, "limit": limit, "sort": "downloads", "direction": "-1"
    })
    request = urllib.request.Request(url, headers={"User-Agent": "Forge-Foundation/0.2", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=6) as response:
            payload = json.loads(response.read(2_000_000).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise HTTPException(502, "Hugging Face search returned HTTP " + str(exc.code)) from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(502, "Hugging Face search is temporarily unavailable.") from exc
    if not isinstance(payload, list):
        raise HTTPException(502, "Unexpected response from Hugging Face search.")
    models_out = []
    for item in payload[:limit]:
        if not isinstance(item, dict):
            continue
        repo_id = item.get("modelId") or item.get("id")
        if not isinstance(repo_id, str) or not repo_id or len(repo_id) > 240:
            continue
        models_out.append({
            "id": repo_id,
            "downloads": item.get("downloads", 0),
            "likes": item.get("likes", 0),
            "pipeline_tag": item.get("pipeline_tag"),
            "library_name": item.get("library_name"),
            "gated": bool(item.get("gated")),
            "cached": _resolve_cached_model_path(repo_id) is not None,
        })
    return {"models": models_out}

@app.get("/api/datasets")
def datasets() -> dict[str, Any]:
    items = []
    for folder in sorted(DATASETS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        meta = folder / "dataset.json"
        if meta.exists():
            try:
                items.append(json.loads(meta.read_text(encoding="utf-8")))
            except Exception:
                pass
    return {"datasets": items}

def write_validated_rows(rows_iter, out_path: Path) -> tuple[int, str, list[str], dict[str, int], dict[str, int]]:
    """Validate rows one at a time and write train.jsonl incrementally.

    Rows are never all held in memory, so a multi-gigabyte JSONL streams
    through instead of blowing up the server. All rows must share one
    format; a mixed-format file is rejected. Returns (count, kind, fields,
    think_stats, vision_stats).
    """
    kind: str | None = None
    fields: list[str] = []
    count = 0
    think = {"think_rows": 0, "think_blocks": 0, "unclosed_think": 0, "reasoning_rows": 0, "reasoning_blocks": 0, "reasoning_answer_rows": 0}
    vision = {"vision_rows": 0, "image_refs": 0, "url_images": 0, "local_images": 0}
    with out_path.open("w", encoding="utf-8") as out:
        for row in rows_iter:
            if not isinstance(row, dict):
                raise ValueError("Dataset must contain JSON objects.")
            row = normalize_training_row(row)
            row_kind, row_fields = validate_rows([row])
            if kind is None:
                kind, fields = row_kind, row_fields
            elif row_kind != kind:
                raise ValueError("Dataset mixes formats: first rows are " + str(kind) + " but a later row is " + str(row_kind) + ". Upload one format per dataset, or train on several datasets together.")
            out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            count += 1
            row_think = think_stats([row])
            row_vision = vision_stats([row])
            for key in think:
                think[key] += row_think[key]
            for key in vision:
                vision[key] += row_vision[key]
    if count == 0:
        raise ValueError("The dataset has no examples.")
    assert kind is not None
    return count, kind, fields, think, vision


def jsonl_dicts(lines) -> Any:
    """Yield row dicts from JSONL text lines, with line numbers on bad JSON."""
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON on line " + str(i) + ": " + str(exc)) from exc


def csv_dicts(path: Path, delimiter: str = ",", compressed: bool = False) -> Any:
    """Compatibility wrapper for the shared CSV/TSV schema normalizer."""
    return ingest_csv_dicts(path, delimiter=delimiter, compressed=compressed)


def parquet_dicts(path: Path) -> Any:
    """Stream Parquet record batches into the same validated row pipeline."""
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise ValueError("Parquet uploads need PyArrow. Install Forge's dataset dependencies and retry.") from exc
    try:
        source = parquet.ParquetFile(path)
        for batch in source.iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                yield row
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not read this Parquet dataset: " + str(exc)) from exc


@app.post("/api/datasets")
@fresh_start_guard
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = Path(file.filename or "dataset.jsonl").name
    suffix = dataset_suffix(filename)
    compressed = suffix.endswith(".gz")
    ext = suffix[:-3] if compressed else suffix
    if suffix not in SUPPORTED_UPLOAD_SUFFIXES:
        raise HTTPException(415, "Unsupported upload. Use JSONL/NDJSON/JSON, CSV/TSV, Parquet/Arrow/Feather, "
                                "TXT/Markdown/HTML/XML/RTF, PDF, DOCX/PPTX/ODT/EPUB, gzip text datasets, "
                                "or a ZIP vision bundle.")
    # No size limit: the upload streams to a temp file in 1 MB chunks, and
    # JSONL/CSV/ZIP rows stream through validation, so a multi-gigabyte
    # dataset never sits in server memory. The practical limit is free disk
    # on this Mac. (TXT is one document and JSON arrays are parsed whole,
    # so those two formats are still bounded by memory at validation.)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = Path(tmp.name)
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                tmp.write(chunk)
        assert tmp_path is not None
        size = tmp_path.stat().st_size
        dataset_id = uuid.uuid4().hex[:12]
        folder = DATASETS / dataset_id
        folder.mkdir(parents=True)
        try:
            if ext == ".zip":
                # Vision dataset bundle: a ZIP with train.jsonl plus its images.
                # Zip-slip protection: no absolute paths, no parent traversal,
                # no symlinks (unix file-type bits in external_attr).
                with zipfile.ZipFile(tmp_path) as archive:
                    if any((info.external_attr >> 16) & 0o170000 == 0o120000 for info in archive.infolist()):
                        raise ValueError("ZIP bundles must not contain symlinks.")
                    names = [info.filename for info in archive.infolist() if not info.is_dir()]
                    jsonl_names = sorted(name for name in names if name.lower().endswith(".jsonl"))
                    if not jsonl_names:
                        raise ValueError("ZIP bundle needs a .jsonl file (train.jsonl).")
                    main = "train.jsonl" if "train.jsonl" in jsonl_names else jsonl_names[0]
                    with archive.open(main, "r") as raw_stream:
                        count, kind, fields, stats, vstats = write_validated_rows(
                            jsonl_dicts(io.TextIOWrapper(raw_stream, encoding="utf-8-sig")), folder / "train.jsonl")
                    bundled: set[str] = set()
                    for name in names:
                        if name == main:
                            continue
                        parts = Path(name).parts
                        if Path(name).is_absolute() or ".." in parts:
                            raise ValueError("ZIP bundle contains an unsafe path: " + name)
                        target = folder / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(name, "r") as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst, length=1024 * 1024)
                        bundled.add(name)
                    # Local image references must resolve inside the bundle.
                    if vstats["local_images"]:
                        with (folder / "train.jsonl").open("r", encoding="utf-8") as handle:
                            for row in jsonl_dicts(handle):
                                for ref in row_images(row):
                                    if ref.startswith("http://") or ref.startswith("https://") or ref.startswith("data:"):
                                        continue
                                    if ref not in bundled:
                                        raise ValueError("Image not found in the ZIP bundle: " + ref)
            elif ext in {".jsonl", ".ndjson"}:
                with open_dataset_text(tmp_path, compressed=compressed) as handle:
                    count, kind, fields, stats, vstats = write_validated_rows(
                        jsonl_dicts(handle), folder / "train.jsonl"
                    )
            elif ext in DOCUMENT_EXTENSIONS:
                # Source documents become raw-text CPT corpora, not fabricated SFT pairs.
                source_text = document_text(tmp_path, ext, compressed=compressed)
                count, kind, fields, stats, vstats = write_validated_rows(
                    iter([{"text": source_text}]), folder / "train.jsonl"
                )
            elif ext == ".csv":
                count, kind, fields, stats, vstats = write_validated_rows(
                    csv_dicts(tmp_path, compressed=compressed), folder / "train.jsonl"
                )
            elif ext == ".tsv":
                count, kind, fields, stats, vstats = write_validated_rows(
                    csv_dicts(tmp_path, delimiter="\t", compressed=compressed), folder / "train.jsonl"
                )
            elif ext == ".parquet":
                count, kind, fields, stats, vstats = write_validated_rows(
                    parquet_dicts(tmp_path), folder / "train.jsonl"
                )
            elif ext in {".arrow", ".feather"}:
                count, kind, fields, stats, vstats = write_validated_rows(
                    arrow_dicts(tmp_path, ext), folder / "train.jsonl"
                )
            else:
                with open_dataset_text(tmp_path, compressed=compressed) as handle:
                    parsed = json.load(handle)
                count, kind, fields, stats, vstats = write_validated_rows(
                    json_rows(parsed), folder / "train.jsonl"
                )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, AttributeError, zipfile.BadZipFile) as exc:
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(422, str(exc)) from exc
        except OSError as exc:
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(507, "Could not store the dataset (disk full?): " + str(exc)) from exc
        except Exception as exc:
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(422, "Could not parse this dataset: " + str(exc)) from exc
        display_format = suffix.lstrip(".").upper().replace(".", "+")
        record = {"id": dataset_id, "name": filename, "file_format": display_format, "compressed": compressed, "examples": count, "format": kind, "fields": fields, "bytes": size, "created_at": now(),
                  "think_rows": stats["think_rows"], "think_blocks": stats["think_blocks"],
                  "unclosed_think": stats["unclosed_think"],
                  "reasoning_rows": stats["reasoning_rows"], "reasoning_blocks": stats["reasoning_blocks"],
                  "reasoning_answer_rows": stats["reasoning_answer_rows"],
                  "vision_rows": vstats["vision_rows"], "image_refs": vstats["image_refs"],
                  "url_images": vstats["url_images"], "local_images": vstats["local_images"]}
        (folder / "dataset.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        return record
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict[str, str]:
    """Delete one uploaded dataset unless a live training run still uses it."""
    dataset_id = safe_id(dataset_id)
    folder = DATASETS / dataset_id
    if not folder.is_dir() or not (folder / "dataset.json").is_file():
        raise HTTPException(404, "Dataset not found.")

    with LOCK:
        for job in JOBS.values():
            if job.get("kind") != "training" or job.get("status") not in {"queued", "running", "paused", "canceling"}:
                continue
            job_dataset_ids = job.get("dataset_ids") or ([job.get("dataset_id")] if job.get("dataset_id") else [])
            if dataset_id in job_dataset_ids:
                raise HTTPException(409, "This dataset is used by an active training run. Cancel or finish that run before deleting it.")

    try:
        shutil.rmtree(folder)
    except OSError as exc:
        raise HTTPException(500, "Could not delete the dataset: " + str(exc)) from exc
    return {"deleted": dataset_id}


@app.post("/api/train")
@fresh_start_guard
def train(body: TrainRequest) -> dict[str, Any]:
    # MIC always creates a fresh model from the Zeither Kernel architecture blueprint.
    # The kernel weights are never loaded; CPT supplies the next-token objective.
    if body.training_method not in {"standard", "mic"}:
        raise HTTPException(400, "Unknown training method.")
    is_mic = body.training_method == "mic"
    if is_mic:
        body.from_scratch = True
        body.training_mode = "cpt"
        body.fine_tune_type = "full"
        body.compute_target = "local"
        if body.validation_fraction > 0:
            raise HTTPException(400, "MIC currently uses a single interleaved training corpus. Disable the validation split and evaluate the completed model separately.")
        if body.learning_rate > FMT_MAX_LEARNING_RATE:
            raise HTTPException(400, "MIC learning rate exceeds the from-scratch training ceiling.")
    if body.from_scratch and not body.model.strip():
        # FMT needs architecture and tokenizer files, never pretrained weights.
        # Keep a Forge supplied blueprint so the user does not have to select a
        # starting model just to create a randomly initialised network.
        body.model = DEFAULT_MODEL
    elif not body.model.strip():
        raise HTTPException(400, "Enter a starting model for this fine-tuning method.")
    # Multi-dataset runs: dataset_ids wins when given, otherwise the single
    # dataset_id (the old UI and API shape). Rows are combined in the order
    # given, and every dataset must share one format — mlx-lm and the CUDA
    # worker both read a single data folder with one format.
    raw_ids = body.dataset_ids if body.dataset_ids else ([body.dataset_id] if body.dataset_id and body.dataset_id.strip() else [])
    if not raw_ids:
        raise HTTPException(400, "Upload a dataset first.")
    dataset_ids = [safe_id(raw) for raw in raw_ids]
    dataset_dirs = [DATASETS / did for did in dataset_ids]
    for d in dataset_dirs:
        if not (d / "train.jsonl").exists():
            raise HTTPException(404, "Upload a valid training dataset first.")
    dataset_id = dataset_ids[0]
    dataset_dir = dataset_dirs[0]
    multi = len(dataset_dirs) > 1
    formats = [dataset_format_for(d) for d in dataset_dirs]
    known_formats = sorted({f for f in formats if f})
    if len(known_formats) > 1 and body.training_mode != "cpt":
        raise HTTPException(400, "Multiple datasets must share one format to train together (got " + ", ".join(known_formats) + ").")
    # CPT converts every row to plain text first, so mixed text/chat/
    # prompt-completion/Q+A datasets can train together as CPT text.
    # SFT still needs one format, because mlx-lm reads the stored rows as-is.
    combined_format = known_formats[0] if known_formats else None
    if body.fine_tune_type not in {"lora", "dora", "full"}:
        raise HTTPException(400, "Choose LoRA, DoRA, or full fine-tuning.")
    cpt_error = validate_training_mode(body.training_mode, combined_format,
                                        body.compute_target, body.fine_tune_type, body.learning_rate,
                                        body.from_scratch)
    if cpt_error:
        raise HTTPException(400, cpt_error)
    if body.from_scratch:
        if body.training_mode != "cpt" or body.fine_tune_type != "full":
            raise HTTPException(400, "FMT builds a model from scratch and trains it with CPT on all weights. Choose the CPT objective and full fine-tuning.")
        if body.compute_target != "local":
            raise HTTPException(400, "FMT is local MLX only in Forge.")
        if body.resume_run_id:
            raise HTTPException(400, "FMT starts from random weights, so it cannot continue from a checkpoint.")
    controls_error = validate_training_controls(body.num_layers, body.validation_fraction, body.compute_target)
    if controls_error:
        raise HTTPException(400, controls_error)
    think = {"think_rows": 0, "think_blocks": 0, "unclosed_think": 0, "reasoning_rows": 0, "reasoning_blocks": 0, "reasoning_answer_rows": 0}
    for d in dataset_dirs:
        stats = think_stats_for(d)
        for key in think:
            think[key] += stats[key]
    if body.reasoning_training:
        if body.training_mode == "cpt":
            raise HTTPException(400, "Reasoning-aware training uses SFT so assistant reasoning and final-answer roles stay distinct. CPT trains raw text without role masking.")
        reasoning_error = validate_reasoning_training(combined_format, think)
        if reasoning_error:
            raise HTTPException(400, reasoning_error)
    if body.reasoning_emphasis != "preserve":
        if body.training_mode == "cpt":
            raise HTTPException(400, "Low/Medium/High/Ultra reasoning emphasis is an SFT-only control. Use SFT to preserve assistant reasoning structure; CPT trains raw text without role masking.")
        if think["reasoning_rows"] == 0:
            raise HTTPException(400, "Reasoning emphasis requires <think> spans, reasoning_content fields, or assistant analysis-channel examples in the selected dataset.")
        if think["reasoning_answer_rows"] == 0:
            raise HTTPException(400, "Reasoning examples must include final assistant answers as well as reasoning traces. Analysis-only examples cannot be emphasized.")
        if think["unclosed_think"]:
            raise HTTPException(400, "Reasoning data contains unclosed <think> blocks. Close every reasoning block before training.")
    vstats = {"vision_rows": 0, "image_refs": 0, "url_images": 0, "local_images": 0}
    for d in dataset_dirs:
        stats = vision_stats_for(d)
        for key in vstats:
            vstats[key] += stats[key]
    is_vision = vstats["vision_rows"] > 0
    model_config = _read_model_config(body.model)
    is_ministral3 = _is_ministral3_model(body.model, model_config)
    is_mlx_vlm = is_vision or is_ministral3
    if is_mlx_vlm and not body.vision_training_enabled:
        raise HTTPException(400, "Vision training is disabled. Enable Vision training (MLX-VLM) in the training settings to use image datasets or vision models.")
    if body.from_scratch and is_mlx_vlm:
        raise HTTPException(400, "FMT builds text models only. Choose a text-only kernel.")
    if is_mlx_vlm and body.training_mode == "cpt":
        raise HTTPException(400, "This model/data combination requires MLX-VLM SFT. CPT is not supported by the MLX-VLM training path.")
    if is_mlx_vlm and body.compute_target == "local" and body.fine_tune_type != "lora":
        raise HTTPException(400, "MLX-VLM training in Forge currently supports LoRA adapters.")
    if is_ministral3 and body.compute_target != "local":
        raise HTTPException(400, "Ministral 3 training is currently supported through Forge's local MLX-VLM backend. Remote Transformers training for this architecture is not enabled yet.")
    if is_mlx_vlm and body.compute_target == "local":
        # The mlx-vlm command Forge builds does not take these options, so
        # accepting them would silently ignore a setting the user chose.
        unsupported = []
        if body.resume_run_id:
            unsupported.append("resume from a checkpoint")
        if body.save_every:
            unsupported.append("save every N steps")
        if body.seed is not None:
            unsupported.append("seed")
        if body.num_layers is not None:
            unsupported.append("layer count")
        if body.grad_checkpoint:
            unsupported.append("gradient checkpointing")
        # MLX-VLM currently chooses its own sequence handling. The shared
        # training form has a context-window control for MLX-LM, so ignore
        # that setting for this backend instead of rejecting an otherwise
        # valid VLM run. It is deliberately not passed to mlx_vlm.train.
        if body.max_seq_length is not None:
            body.max_seq_length = None
        if body.steps_per_report != 10:
            unsupported.append("custom reporting interval")
        if body.validation_fraction > 0 and body.steps_per_eval is not None:
            unsupported.append("custom validation interval")
        if unsupported:
            raise HTTPException(400, "MLX-VLM training in Forge does not support " + ", ".join(unsupported) + " yet; unset them or use a compatible training workflow.")
    if body.training_mode == "cpt" and all(cpt_text_stats(d) is None for d in dataset_dirs):
        raise HTTPException(400, "CPT needs a readable dataset with at least one non-empty text, chat, prompt/completion, or Q+A row.")
    if body.compute_target not in {"local", "ssh_cuda"}:
        raise HTTPException(400, "Choose local MLX or remote SSH GPU compute.")
    if body.compute_target == "local":
        metal, message = cached_metal_status()
        if not metal:
            raise HTTPException(503, message)
        if is_mlx_vlm:
            needs_vlm = deps.check("mlx_vision")
            if not needs_vlm["ready"]:
                return dependency_response("mlx_vision", needs_vlm)
    else:
        if body.fine_tune_type != "lora":
            raise HTTPException(400, "Remote CUDA training currently supports LoRA adapters.")
        if not body.ssh_host or not re.fullmatch(SSH_HOST_RE, body.ssh_host):
            raise HTTPException(400, "Enter an SSH host or alias such as root@gpu.example.com.")
        if not re.fullmatch(r"/[A-Za-z0-9_./-]{1,180}", body.remote_directory) or ".." in Path(body.remote_directory).parts:
            raise HTTPException(400, "Remote working directory must be an absolute path without parent traversal.")
        if not shutil.which("ssh") or not shutil.which("scp"):
            raise HTTPException(503, "This Mac needs the system ssh and scp commands for remote training.")
    resume_file = None
    resume_token_offset = 0
    resume_token_offset_approximate = False
    if body.resume_run_id:
        parent = safe_id(body.resume_run_id)
        parent_record = RUNS / parent / "run.json"
        if not parent_record.exists():
            raise HTTPException(404, "The selected checkpoint run does not exist.")
        parent_data = json.loads(parent_record.read_text(encoding="utf-8"))
        resume_token_offset = int(parent_data.get("trained_tokens") or 0)
        resume_token_offset_approximate = bool(parent_data.get("trained_tokens_approximate"))
        if parent_data.get("compute_target", "local") != body.compute_target:
            raise HTTPException(400, "Continue from a checkpoint created on the same compute target.")
        parent_adapter = RUNS / parent / "adapters"
        if body.compute_target == "local":
            resume_file = parent_adapter / "adapters.safetensors"
        else:
            resume_file = parent_adapter
        if not resume_file.exists():
            raise HTTPException(404, "The selected run has no saved adapter checkpoint.")
    # Missing dependencies are reported only once the request is otherwise valid, just before a run is created.
    if body.compute_target == "local":
        needs = deps.check("mlx_training")
        if not needs["ready"]:
            return dependency_response("mlx_training", needs)
    model_argument = _resolve_model_argument(body.model) if body.compute_target == "local" else body.model
    if is_ministral3 and body.compute_target == "local":
        try:
            model_argument = _resolve_mlx_vlm_model(body.model)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    run_id = uuid.uuid4().hex[:12]
    run_dir = RUNS / run_id
    adapter_dir = run_dir / "adapters"
    # Decide every example before a run folder exists, so bad rows or CPT
    # settings are rejected with a clear message and leave nothing behind.
    try:
        plan = plan_training_data(body, dataset_dirs, is_vision)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    needs_run_data = is_mic or is_vision or body.training_mode == "cpt" or multi or body.validation_fraction > 0 or body.reasoning_emphasis != "preserve" or plan.get("force_materialize", False)
    data_dir = dataset_dir
    run_dir.mkdir(parents=True)
    scratch_dir = None
    if body.from_scratch:
        # FMT: a literal model is initialised from the kernel's architecture before
        # training. The kernel's weights are never loaded.
        scratch_dir = run_dir / "scratch_model"
        try:
            _build_fmt_scratch_model(model_argument, scratch_dir, body.seed or 0)
            if is_mic:
                (scratch_dir / "zeither_kernel.json").write_text(json.dumps({
                    "name": "Zeither Kernel",
                    "role": "architecture_and_tokenizer_blueprint_only",
                    "pretrained_weights_loaded": False,
                    "initialization": "random",
                    "training_method": "MIC",
                    "execution_engine": "MLX-LM",
                    "objective": "CPT_next_token_prediction",
                }, indent=2) + "\n", encoding="utf-8")
        except RuntimeError as exc:
            shutil.rmtree(run_dir, ignore_errors=True)
            label = "MIC" if is_mic else "FMT"
            raise HTTPException(422, label + " could not build the model from the kernel: " + str(exc)) from exc
        model_argument = str(scratch_dir)
    try:
        if needs_run_data:
            # Run-specific data folder: the shared dataset folder is never rewritten.
            data_dir = run_dir / "data"
            data_dir.mkdir(parents=True)
            if is_vision:
                state: dict[str, Any] = {"resolved": {}, "used_names": set()}
                train_examples, _ = prepare_vision_data_pairs(plan["train"], data_dir, "train.jsonl", state)
                valid_examples = None
                if plan["valid"] is not None:
                    valid_examples, _ = prepare_vision_data_pairs(plan["valid"], data_dir, "valid.jsonl", state)
            elif is_mic:
                source_paths = [folder / "train.jsonl" for folder in dataset_dirs]
                mic_manifest = prepare_mic_corpus(
                    source_paths, data_dir / "train.jsonl", row_to_cpt_text,
                    plan["cpt_context_limit"],
                )
                train_examples = mic_manifest["training_chunks"]
                valid_examples = None
            elif body.training_mode == "cpt" and plan.get("stream_cpt"):
                source_paths = [folder / "train.jsonl" for folder in dataset_dirs]
                _, train_examples = write_cpt_jsonl_stream(
                    source_paths,
                    data_dir / "train.jsonl",
                    row_to_cpt_text,
                    plan["cpt_context_limit"],
                )
                valid_examples = None
            elif body.training_mode == "cpt" and plan.get("stream_cpt_split"):
                source_paths = [folder / "train.jsonl" for folder in dataset_dirs]
                train_examples, valid_examples = write_cpt_split_streams(
                    source_paths,
                    data_dir / "train.jsonl",
                    data_dir / "valid.jsonl",
                    row_to_cpt_text,
                    plan["cpt_context_limit"],
                    plan["cpt_split"]["fraction"],
                    plan["cpt_split"]["seed"],
                )
            elif plan.get("stream_sft"):
                source_paths = [folder / "train.jsonl" for folder in dataset_dirs]
                train_examples = write_combined_jsonl_stream(source_paths, data_dir / "train.jsonl")
                valid_examples = None
            else:
                write_jsonl(data_dir / "train.jsonl", plan["train"])
                train_examples = len(plan["train"])
                valid_examples = None
                if plan["valid"] is not None:
                    write_jsonl(data_dir / "valid.jsonl", plan["valid"])
                    valid_examples = len(plan["valid"])
        else:
            train_examples = plan["train_count"]
            valid_examples = None
    except ValueError as exc:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise HTTPException(400, str(exc)) from exc
    except Exception:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    if is_mlx_vlm and body.compute_target == "local":
        # mlx-vlm training: SFT on completions, LoRA adapter to a file.
        # Only flags shown in mlx-vlm's own training examples are passed;
        # unknown flags would fail the run on the Mac instead of training.
        command = [sys.executable, "-m", "mlx_vlm.train", "--model", model_argument, "--data", str(data_dir),
                   "--iters", str(body.iterations), "--learning-rate", str(body.learning_rate),
                   "--batch-size", str(body.batch_size),
                   "--adapter-file", str(adapter_dir / "adapters.safetensors"), "--train-on-completions"]
    else:
        command = [sys.executable, "-m", "mlx_lm", "lora", "--model", model_argument, "--train", "--data", str(data_dir), "--iters", str(body.iterations), "--learning-rate", str(body.learning_rate), "--batch-size", str(CPT_BATCH_SIZE if body.training_mode == "cpt" else body.batch_size), "--fine-tune-type", body.fine_tune_type, "--adapter-path", str(adapter_dir), "--steps-per-report", str(body.steps_per_report)]
        if body.training_mode == "cpt":
            # Same mlx-lm trainer, but with the chunked CPT loss (cpt_loss.py) that never
            # materialises the full [batch, seq, vocab] logits tensor.
            command = [sys.executable, str(Path(__file__).resolve().parent / "cpt_train.py")] + command[4:]
    if not (is_mlx_vlm and body.compute_target == "local"):
        # mlx-lm flags do not apply to the mlx-vlm training command above.
        # Frequent recovery points limit lost work if the OS terminates a
        # memory-heavy CPT process. An explicit user interval still wins.
        effective_save_every = body.save_every or (10 if body.training_mode == "cpt" else None)
        if effective_save_every:
            command += ["--save-every", str(effective_save_every)]
        if body.seed is not None:
            command += ["--seed", str(body.seed)]
        if body.num_layers is not None:
            command += ["--num-layers", str(body.num_layers)]
        elif body.fine_tune_type == "full":
            # MLX-LM defaults to training only the last 16 layers. Full
            # fine-tuning should mean all layers unless the user opts into a
            # narrower layer count explicitly.
            command += ["--num-layers", "-1"]
        if body.validation_fraction > 0:
            command += ["--steps-per-eval", str(body.steps_per_eval or 200), "--val-batches", "25"]
    if body.training_mode == "cpt":
        # Text rows are trained with loss on the full sequence (no chat
        # template, no prompt masking). Do NOT pass --mask-prompt here: it
        # would restrict loss to a "response" that CPT text rows do not have.
        # CPT context is additionally capped by memory_guard.py according to
        # physical RAM; the UI/API value is an upper bound, not a promise that
        # the full context fits on every device.
        command += ["--max-seq-length", str(body.max_seq_length or CPT_CONTEXT_WINDOW_DEFAULT)]
        # CPT is memory-constrained even with LoRA: keep micro-batches at one
        # sequence and recompute transformer activations during backprop.
        if "--grad-checkpoint" not in command:
            command += ["--grad-checkpoint"]
    elif body.max_seq_length:
        command += ["--max-seq-length", str(body.max_seq_length)]
    if not (is_mlx_vlm and body.compute_target == "local"):
        if body.grad_checkpoint and "--grad-checkpoint" not in command:
            command += ["--grad-checkpoint"]
        if body.resume_run_id and body.compute_target == "local":
            command += ["--resume-adapter-file", str(resume_file)]
    effective_num_layers = body.num_layers if body.num_layers is not None else (-1 if body.fine_tune_type == "full" else None)
    effective_grad_checkpoint = body.grad_checkpoint or body.training_mode == "cpt"
    meta = {"id": run_id, "model": body.model, "model_path": model_argument if model_argument != body.model else None, "training_backend": ("mlx_vlm" if is_mlx_vlm and body.compute_target == "local" else "mlx_lm" if body.compute_target == "local" else "transformers_peft"), "dataset_id": dataset_id, "dataset_ids": dataset_ids, "dataset_formats": known_formats, "cpt_converted_to_text": body.training_mode == "cpt", "iterations": body.iterations, "learning_rate": body.learning_rate, "batch_size": CPT_BATCH_SIZE if body.training_mode == "cpt" else body.batch_size, "fine_tune_type": body.fine_tune_type, "training_mode": body.training_mode, "training_method": body.training_method, "execution_engine": "MLX-LM" if is_mic else None, "mic_manifest": mic_manifest if is_mic else None, "from_scratch": body.from_scratch, "scratch_model_path": str(scratch_dir) if scratch_dir else None, "reasoning_training": body.reasoning_training, "reasoning_emphasis": body.reasoning_emphasis, "think_rows": think["think_rows"], "think_blocks": think["think_blocks"], "reasoning_rows": think["reasoning_rows"], "reasoning_blocks": think["reasoning_blocks"], "reasoning_answer_rows": think["reasoning_answer_rows"], "reasoning_added_rows": plan.get("reasoning_added_rows", 0), "reasoning_train_percent": plan.get("reasoning_train_percent", 0.0), "vision_rows": vstats["vision_rows"], "image_refs": vstats["image_refs"], "max_seq_length": body.max_seq_length or (CPT_CONTEXT_WINDOW_DEFAULT if body.training_mode == "cpt" else None), "save_every": body.save_every or (10 if body.training_mode == "cpt" else None), "steps_per_report": body.steps_per_report, "seed": body.seed, "num_layers": effective_num_layers, "grad_checkpoint": effective_grad_checkpoint, "validation_fraction": body.validation_fraction, "steps_per_eval": body.steps_per_eval, "train_examples": train_examples, "valid_examples": valid_examples, "adapter_path": str(adapter_dir), "compute_target": body.compute_target, "memory_guard_enabled": body.compute_target == "local", "memory_reserve_gb": 4.0 if body.compute_target == "local" else None, "memory_cap_strategy": "dynamic MLX allocation ceiling with a 4 GB host reserve" if body.compute_target == "local" else None, "status": "queued", "base_parameters": None, "adapter_parameters": None, "total_parameters": None, "parameter_count_source": None, "parameter_count_error": None, "trained_tokens": None, "trained_tokens_approximate": False, "trained_tokens_offset": resume_token_offset, "trained_tokens_offset_approximate": resume_token_offset_approximate, "created_at": now()}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with LOCK:
        JOBS[run_id] = {**meta, "kind": "training", "status": "queued", "progress": 0, "step": 0, "loss": None, "logs": []}
        if is_ministral3:
            JOBS[run_id]["logs"].append({
                "time": now(),
                "text": "Detected Ministral 3. Using the MLX-VLM SFT backend and MLX-native BF16 checkpoint " + model_argument + " (source: " + body.model + ").",
            })
    if body.compute_target == "ssh_cuda":
        with LOCK:
            JOBS[run_id]["remote_host"] = body.ssh_host
        _persist_job_runtime(run_id)
        start_remote_job(run_id, body, data_dir, run_dir, adapter_dir)
    else:
        start_job(run_id, command)
    return {"id": run_id, "status": "queued", "adapter_path": str(adapter_dir)}

class AutoTrainRequest(BaseModel):
    train: TrainRequest
    benchmarks: list[str] = Field(default_factory=lambda: ["arc_challenge", "mmlu"], max_length=12)
    max_samples: int = Field(default=200, ge=10, le=5000)


@app.get("/api/benchmarks")
def list_benchmarks() -> dict[str, Any]:
    return {"benchmarks": [{
        "id": key, "name": spec["name"], "metric": spec["metric"],
        "dataset": spec["dataset"], "category": spec.get("category"),
        "public_subset": spec.get("public_subset", False),
        "public_task_count": spec.get("public_task_count"),
        "full_research_task_count": spec.get("full_research_task_count"),
    } for key, spec in BENCHMARKS.items()]}


@app.get("/api/gdpval/tasks")
def list_gdpval_tasks(exclude_mature: bool = True, offline: bool = False) -> dict[str, Any]:
    from gdpval_eval import filter_tasks, load_gdpval_tasks
    try:
        loaded = load_gdpval_tasks(DATA / "gdpval", offline=offline)
        filtered = filter_tasks(loaded["tasks"], exclude_mature=exclude_mature)
        sectors = sorted({task["sector"] for task in filtered["tasks"]})
        occupations = sorted({task["occupation"] for task in filtered["tasks"]})
        return {
            **filtered,
            "revision": loaded["revision"],
            "sectors": sectors,
            "occupations": occupations,
            "missing_assets": loaded["missing_assets"],
            "public_subset_task_count": 220,
            "full_research_task_count": 1320,
        }
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc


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
@fresh_start_guard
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
    _start_job_thread(run_id, _autotrain_watch, "forge-autotrain-" + run_id, (run_id,))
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

def _is_mlx_vlm_checkpoint(model_path: str) -> bool:
    """Detect common MLX-VLM architectures from local config or a Hub model ID."""
    path = Path(model_path).expanduser()
    markers = ("mistral3", "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "llava",
               "gemma3", "paligemma", "idefics", "smolvlm", "pixtral",
               "internvl", "minicpmv", "vision")
    identity = str(model_path).lower().replace("-", "_").replace(".", "_")
    config_path = path / "config.json" if path.is_dir() else None
    if not config_path or not config_path.is_file():
        return any(marker in identity for marker in markers)
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return any(marker in identity for marker in markers)
    model_type = str(config.get("model_type") or "").lower()
    architectures = " ".join(str(item) for item in config.get("architectures", [])).lower()
    return any(marker in model_type or marker in architectures for marker in markers) or bool(config.get("vision_config"))


def _resolve_evaluation_export(export_id: str | None) -> tuple[str | None, dict[str, Any] | None]:
    """Resolve a completed local MLX or Forge Ternary export for benchmarking."""
    if not export_id:
        return None, None
    export_id = safe_id(export_id)
    record_path = EXPORTS / export_id / "export.json"
    if not record_path.is_file():
        raise HTTPException(404, "The selected exported model was not found.")
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(500, "The selected export record could not be read.") from exc
    with LOCK:
        live = JOBS.get(export_id, {})
        status = live.get("status", record.get("status"))
    if status != "completed":
        raise HTTPException(409, "Wait for the export to finish before benchmarking it.")
    output_format = record.get("format")
    if output_format not in {"mlx", "ternary", "ternary_mlx"}:
        raise HTTPException(400, "Benchmarking exported artifacts currently supports MLX, Forge Ternary, and Ternary + MLX exports. GGUF and Hub exports need a compatible inference runtime.")
    output = Path(str(record.get("output") or "")).expanduser().resolve()
    if output_format == "ternary_mlx":
        ternary_output = output / "Ternary"
        output = output / "MLX"
    else:
        ternary_output = output
    if not output.is_dir() or not (output / "config.json").is_file():
        raise HTTPException(400, "The exported model directory is missing config.json. Re-export the model before benchmarking.")
    if output_format in {"ternary", "ternary_mlx"}:
        try:
            from ternary_quant import verify_ternary_artifact
            verify_ternary_artifact(ternary_output)
        except Exception as exc:
            raise HTTPException(400, "The Forge Ternary artifact failed verification: " + str(exc)[:500]) from exc
    return str(output), record


@app.post("/api/evaluations")
@fresh_start_guard
def create_evaluation(body: EvaluationRequest) -> dict[str, Any]:
    if body.benchmark not in SUPPORTED_BENCHMARKS:
        raise HTTPException(400, "Choose a supported benchmark. See GET /api/benchmarks.")
    exported_model, export_record = _resolve_evaluation_export(body.export_id)
    runtime = "mlx" if exported_model else body.runtime
    requested_model = body.model
    model_id = exported_model or body.model
    adapter_path = None if exported_model else body.adapter_path
    if runtime not in ENGINES:
        raise HTTPException(400, "Choose one of: " + ", ".join(ENGINES) + ".")
    if exported_model and body.runtime not in {"mlx", "transformers"}:
        raise HTTPException(400, "An exported local model must be benchmarked with a local runtime.")
    if runtime in REMOTE_ENGINES:
        if body.runtime == "openai_compatible" and not body.endpoint:
            raise HTTPException(400, "Add an endpoint URL in connection settings first.")
        try:
            validate_endpoint(body.endpoint or DEFAULT_OLLAMA)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    else:
        _local_ready(runtime)
        _local_adapter(adapter_path, runtime)
    if body.benchmark.startswith("swebench_"):
        if not shutil.which("docker"):
            raise HTTPException(400, "SWE-bench requires a running Docker-compatible container runtime. Install and start one first.")
        try:
            import docker
            docker.from_env().ping()
            __import__("swebench")
        except Exception as exc:
            raise HTTPException(400, "SWE-bench setup is incomplete. Install the optional swebench package and start a reachable Docker-compatible runtime. " + str(exc)[:240]) from exc
    needs = deps.check("benchmark_datasets")
    if not needs["ready"]:
        return dependency_response("benchmark_datasets", needs)
    checkpoint_path = _resolve_model_argument(model_id) if runtime == "mlx" else model_id
    if runtime == "mlx":
        model_id = checkpoint_path
    if runtime == "mlx" and (_is_mlx_vlm_checkpoint(checkpoint_path) or body.benchmark == "chartqa"):
        needs = deps.check("mlx_vision")
        if not needs["ready"]:
            return dependency_response("mlx_vision", needs)
    eval_id = uuid.uuid4().hex[:12]
    folder = EVALUATIONS / eval_id
    folder.mkdir(parents=True)
    meta = {"id": eval_id, "kind": "evaluation", "benchmark": body.benchmark, "model": model_id, "model_label": (export_record.get("model_metadata", {}).get("name") or Path(model_id).name) if export_record else requested_model, "runtime": runtime, "export_id": body.export_id, "export_format": export_record.get("format") if export_record else None, "adapter_path": adapter_path if runtime in {"mlx", "transformers"} else None, "max_samples": body.max_samples, "max_new_tokens": body.max_new_tokens, "reasoning_effort": body.reasoning_effort, "cost_limit": body.cost_limit, "task_ids": body.task_ids, "exclude_mature": body.exclude_mature, "offline": body.offline, "status": "queued", "progress": 0, "step": 0, "iterations": body.max_samples, "created_at": now(), "logs": []}
    (folder / "evaluation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with LOCK:
        JOBS[eval_id] = meta
    request_data = {"id": eval_id, "benchmark": body.benchmark, "model": model_id, "runtime": runtime, "adapter_path": (str(_local_adapter(adapter_path, runtime)) if adapter_path else None) if runtime in {"mlx", "transformers"} else None, "endpoint": body.endpoint, "api_key": body.api_key, "max_samples": body.max_samples, "cost_limit": body.cost_limit, "max_new_tokens": body.max_new_tokens, "reasoning_effort": body.reasoning_effort, "export_id": body.export_id, "task_ids": body.task_ids, "exclude_mature": body.exclude_mature, "offline": body.offline, "gdpval_cache_dir": str(DATA / "gdpval"), "output": str(folder / "evaluation.json")}
    start_job(eval_id, [sys.executable, str(ROOT / "benchmark_eval.py")], input_data=json.dumps(request_data))
    return {"id": eval_id, "status": "queued"}


@app.post("/api/evaluations/suite")
@fresh_start_guard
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
    if "gdpval" in benchmarks:
        raise HTTPException(400, "GDPval requires a dedicated work-product run.")

    exported_model, export_record = _resolve_evaluation_export(body.export_id)
    runtime = "mlx" if exported_model else body.runtime
    requested_model = body.model
    model_id = exported_model or body.model
    adapter_path = None if exported_model else body.adapter_path
    if runtime not in ENGINES:
        raise HTTPException(400, "Choose one of: " + ", ".join(ENGINES) + ".")
    if exported_model and body.runtime not in {"mlx", "transformers"}:
        raise HTTPException(400, "An exported local model must be benchmarked with a local runtime.")
    if runtime in REMOTE_ENGINES:
        if body.runtime == "openai_compatible" and not body.endpoint:
            raise HTTPException(400, "Add an endpoint URL in connection settings first.")
        try:
            validate_endpoint(body.endpoint or DEFAULT_OLLAMA)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    else:
        _local_ready(runtime)
        _local_adapter(adapter_path, runtime)

    needs = deps.check("benchmark_datasets")
    if not needs["ready"]:
        return dependency_response("benchmark_datasets", needs)
    checkpoint_path = _resolve_model_argument(model_id) if runtime == "mlx" else model_id
    if runtime == "mlx":
        model_id = checkpoint_path
    if runtime == "mlx" and (_is_mlx_vlm_checkpoint(checkpoint_path) or "chartqa" in benchmarks):
        needs = deps.check("mlx_vision")
        if not needs["ready"]:
            return dependency_response("mlx_vision", needs)

    eval_id = uuid.uuid4().hex[:12]
    folder = EVALUATIONS / eval_id
    folder.mkdir(parents=True)
    meta = {
        "id": eval_id, "kind": "evaluation", "benchmark": "suite",
        "benchmarks": benchmarks, "model": model_id, "model_label": (export_record.get("model_metadata", {}).get("name") or Path(model_id).name) if export_record else requested_model, "runtime": runtime, "export_id": body.export_id, "export_format": export_record.get("format") if export_record else None,
        "adapter_path": adapter_path if runtime in {"mlx", "transformers"} else None,
        "max_samples": body.max_samples, "max_new_tokens": body.max_new_tokens,
        "reasoning_effort": body.reasoning_effort, "status": "queued", "progress": 0, "step": 0,
        "iterations": len(benchmarks), "created_at": now(), "logs": [],
    }
    (folder / "evaluation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with LOCK:
        JOBS[eval_id] = meta
    request_data = {
        "id": eval_id, "benchmark": "suite", "benchmarks": benchmarks,
        "model": model_id, "runtime": runtime,
        "adapter_path": (str(_local_adapter(adapter_path, runtime)) if adapter_path else None)
            if runtime in {"mlx", "transformers"} else None,
        "endpoint": body.endpoint, "api_key": body.api_key,
        "max_samples": body.max_samples, "max_new_tokens": body.max_new_tokens,
        "reasoning_effort": body.reasoning_effort, "export_id": body.export_id, "output": str(folder / "evaluation.json"),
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


@app.get("/api/evaluations/{eval_id}/report.pdf")
def export_official_evaluation_report(eval_id: str) -> FileResponse:
    """Export a completed evaluation as a Forge-issued, hash-stamped PDF report."""
    eval_id = safe_id(eval_id)
    record = _evaluation_record(eval_id)
    if record.get("status") != "completed":
        raise HTTPException(409, "The official report is available only after the evaluation completes.")
    from official_report import build_official_report, ensure_install_tag
    user_tag = ensure_install_tag(DATA)
    output = EVALUATIONS / eval_id / ("forge-official-report-" + eval_id + ".pdf")
    try:
        stamp = build_official_report(record, output, ROOT / "assets" / "forge-logo.png", user_tag, FORGE_VERSION)
    except ImportError as exc:
        raise HTTPException(503, "PDF report support is unavailable. Install the Forge requirements and retry.") from exc
    return FileResponse(output, media_type="application/pdf", filename=output.name,
        headers={"X-Forge-Report-ID": stamp["report_id"], "X-Forge-SHA256": stamp["sha256"]})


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
    memory_reserve = 4 * 1024 ** 3
    result.update({
        "host_memory_available": vm.available,
        "memory_reserve_bytes": memory_reserve,
        "available_after_reserve_bytes": max(0, vm.available - memory_reserve),
        "device_memory_ceiling_bytes": max(0, vm.total - memory_reserve),
    })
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
        local_pid = process.pid if process else _verified_persisted_pid(job)
    can_signal = bool(process or (body.action == "cancel" and remote_pid and remote_host)
                      or (body.action == "cancel" and isinstance(local_pid, int)))
    if can_signal and body.action in {"pause", "resume", "cancel"}:
        sig = {"pause": signal.SIGSTOP, "resume": signal.SIGCONT, "cancel": signal.SIGTERM}[body.action] if platform.system() != "Windows" else None
        if remote_pid and remote_host and sig is not None:
            signal_name = {"pause": "STOP", "resume": "CONT", "cancel": "TERM"}[body.action]
            try:
                if body.action == "cancel":
                    remote_command = (
                        "pid=" + str(remote_pid) + "; kill -CONT $pid 2>/dev/null || true; "
                        "if kill -0 $pid 2>/dev/null; then kill -TERM $pid 2>/dev/null || true; "
                        "for i in 1 2 3 4 5 6 7 8 9 10 11 12; do "
                        "kill -0 $pid 2>/dev/null || exit 0; sleep 0.25; done; "
                        "kill -KILL $pid 2>/dev/null || true; fi"
                    )
                else:
                    remote_command = "kill -" + signal_name + " " + str(remote_pid)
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
                    os.killpg(local_pid, signal.SIGCONT)  # wake a paused process so it can handle SIGTERM
                os.killpg(local_pid, sig)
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


@app.post("/api/reload-reset")
def reload_reset() -> dict[str, Any]:
    """Clear uploaded datasets and stop/remove active work for a fresh page session."""
    global RESETTING
    with LOCK:
        if RESETTING:
            raise HTTPException(409, "Forge is already resetting.")
        RESETTING = True
    try:
        start_deadline = time.monotonic() + 30
        while time.monotonic() < start_deadline:
            with LOCK:
                inflight = INFLIGHT_STARTS
            if inflight == 0:
                break
            time.sleep(0.05)
        with LOCK:
            if INFLIGHT_STARTS:
                raise HTTPException(503, "Forge could not pause new work for the fresh reload reset.")

        # A server process restart loses the in-memory job table. Rehydrate active
        # run records so persisted PIDs can still be signaled before their folders go.
        _load_active_job_records()
        with LOCK:
            active_ids = [
                job_id for job_id, job in JOBS.items()
                if job.get("status") in {"queued", "running", "paused", "canceling"}
                or (job.get("status") == "canceled" and job.get("cancel_requested"))
            ]
            local_pids = {}
            for job_id in active_ids:
                job = JOBS.get(job_id, {})
                process = PROCESSES.get(job_id)
                pid = process.pid if process else _verified_persisted_pid(job)
                if pid is not None:
                    local_pids[job_id] = pid
            active_downloads = [
                model_id for model_id, download in DOWNLOADS.items()
                if download.get("status") == "downloading"
            ]
            for model_id in active_downloads:
                DOWNLOADS[model_id]["status"] = "canceled"
                DOWNLOADS[model_id]["updated_at"] = now()

        failures: list[str] = []
        for job_id in list(active_ids):
            with LOCK:
                status = JOBS.get(job_id, {}).get("status")
            if status == "canceled":
                continue
            try:
                control_job(job_id, JobControlRequest(action="cancel"))
            except HTTPException as exc:
                with LOCK:
                    status = JOBS.get(job_id, {}).get("status")
                if exc.status_code == 409 and status in {"completed", "failed"}:
                    active_ids.remove(job_id)
                    local_pids.pop(job_id, None)
                else:
                    failures.append(job_id + ": " + str(exc.detail))

        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            with LOCK:
                threads = [thread for job_id in active_ids for thread in JOB_THREADS.get(job_id, set())]
            live_threads = any(thread.is_alive() for thread in threads)
            live_pids = []
            for job_id, pid in local_pids.items():
                try:
                    process = psutil.Process(pid)
                    if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                        live_pids.append(pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            if not live_threads and not live_pids:
                break
            for thread in threads:
                if thread.is_alive():
                    thread.join(timeout=min(0.2, max(0, deadline - time.monotonic())))

        live_pids = []
        for pid in local_pids.values():
            try:
                process = psutil.Process(pid)
                if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                    live_pids.append(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if live_pids:
            for pid in live_pids:
                try:
                    os.killpg(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            kill_deadline = time.monotonic() + 3
            while time.monotonic() < kill_deadline:
                live_pids = []
                for pid in local_pids.values():
                    try:
                        process = psutil.Process(pid)
                        if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                            live_pids.append(pid)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                if not live_pids:
                    break
                time.sleep(0.05)

        with LOCK:
            still_running = [
                job_id for job_id in active_ids
                if any(thread.is_alive() for thread in JOB_THREADS.get(job_id, set()))
            ]
        if failures or still_running or live_pids:
            details = failures
            if still_running:
                details.append("Workers did not stop in time: " + ", ".join(still_running))
            if live_pids:
                details.append("Processes did not stop: " + ", ".join(map(str, live_pids)))
            raise HTTPException(503, "Forge could not finish the fresh reload reset. " + " ".join(details))

        removed: list[str] = []
        with LOCK:
            for job_id in active_ids:
                job = JOBS.pop(job_id, {})
                PROCESSES.pop(job_id, None)
                JOB_THREADS.pop(job_id, None)
                pid = job.get("pid")
                if isinstance(pid, int):
                    PROCESS_SAMPLERS.pop(pid, None)
                kind = job.get("kind")
                folder = RUNS if kind == "training" else EVALUATIONS if kind == "evaluation" else EXPORTS if kind == "export" else None
                if folder is not None:
                    shutil.rmtree(folder / job_id, ignore_errors=True)
                removed.append(job_id)
            for model_id in active_downloads:
                threads = JOB_THREADS.get("download:" + model_id, set())
                if not any(thread.is_alive() for thread in threads):
                    DOWNLOADS.pop(model_id, None)
                    JOB_THREADS.pop("download:" + model_id, None)

        for item in DATASETS.iterdir():
            try:
                if item.is_dir() and not item.is_symlink():
                    shutil.rmtree(item)
                else:
                    item.unlink(missing_ok=True)
            except OSError as exc:
                raise HTTPException(500, "Could not clear uploaded datasets: " + str(exc)) from exc
        return {"reset": True, "removed_jobs": removed, "datasets_removed": True}
    finally:
        with LOCK:
            RESETTING = False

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


@app.get("/api/gdpval/export/{job_id}")
def export_gdpval(job_id: str, format: str = "json") -> FileResponse:
    job_id = safe_id(job_id)
    evaluation = EVALUATIONS / job_id / "evaluation.json"
    if not evaluation.exists():
        raise HTTPException(404, "GDPval evaluation not found.")
    result = json.loads(evaluation.read_text(encoding="utf-8"))
    if result.get("benchmark") != "gdpval":
        raise HTTPException(400, "The selected evaluation is not GDPval.")
    from gdpval_eval import export_gdpval_csv, export_gdpval_json
    folder = EVALUATIONS / job_id
    if format == "csv":
        path = folder / ("gdpval-" + job_id + ".csv")
        export_gdpval_csv(result, path)
        media_type = "text/csv"
    else:
        path = folder / ("gdpval-" + job_id + ".json")
        export_gdpval_json(result, path)
        media_type = "application/json"
    return FileResponse(path, media_type=media_type, filename=path.name)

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

def _chat_history_messages(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Validate and normalize prior visible turns for the same Run chat session."""
    messages: list[dict[str, str]] = []
    for item in history[-40:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        content = content.strip()
        if content:
            messages.append({"role": role, "content": content[:20000]})
    return messages


@app.post("/api/chat")
def chat(body: ChatRequest) -> dict[str, Any]:
    if body.runtime not in ENGINES:
        raise HTTPException(400, "Choose one of: " + ", ".join(ENGINES) + ".")
    if body.runtime in REMOTE_ENGINES:
        messages = ([{"role": "system", "content": body.system}] if body.system else []) + _chat_history_messages(body.history) + [{"role": "user", "content": body.message}]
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
    model_argument = _resolve_model_argument(body.model)
    request_data = {"runtime": body.runtime, "model": model_argument, "message": body.message, "history": _chat_history_messages(body.history), "conversation_id": body.conversation_id, "system": body.system, "image": body.image, "adapter_path": str(adapter) if adapter else None, "max_tokens": body.max_tokens, "temperature": body.temperature, "top_p": body.top_p, "repetition_penalty": body.repetition_penalty, "reasoning_effort": body.reasoning_effort}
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
                messages = ([{"role": "system", "content": body.system}] if body.system else []) + _chat_history_messages(body.history) + [{"role": "user", "content": body.message}]
                engine = remote_engine(body.runtime, body.endpoint, body.model, body.api_key)
                for delta in engine.generate_stream(messages, max_tokens=body.max_tokens, temperature=body.temperature, top_p=body.top_p, repetition_penalty=body.repetition_penalty, image=body.image, reasoning_effort=body.reasoning_effort):
                    if delta:
                        full += delta
                        yield "data: " + json.dumps({"delta": delta}, ensure_ascii=False) + "\n\n"
            else:
                _local_ready(body.runtime)
                adapter = _local_adapter(body.adapter_path, body.runtime)
                model_argument = _resolve_model_argument(body.model)
                request_data = {"runtime": body.runtime, "model": model_argument, "message": body.message, "history": _chat_history_messages(body.history), "conversation_id": body.conversation_id, "system": body.system, "image": body.image, "adapter_path": str(adapter) if adapter else None, "max_tokens": body.max_tokens, "temperature": body.temperature, "top_p": body.top_p, "repetition_penalty": body.repetition_penalty, "reasoning_effort": body.reasoning_effort}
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

def _persist_export_job(job: dict[str, Any]) -> None:
    """Persist a queued/download-waiting export as well as its eventual result."""
    try:
        job_id = safe_id(str(job.get("id", "")))
        target = EXPORTS / job_id / "export.json"
        if target.parent.is_dir():
            target.write_text(json.dumps(job, indent=2), encoding="utf-8")
    except (OSError, TypeError, ValueError):
        pass


def _watch_export_download(job_id: str, model_id: str, command: list[str], env: dict[str, str]) -> None:
    """Start an export as soon as its requested Hugging Face source is cached."""
    last_file = ""
    while True:
        failed_message = ""
        ready = False
        with LOCK:
            job = JOBS.get(job_id)
            if job is None:
                return
            if job.get("cancel_requested") or job.get("status") == "canceled":
                job["status"] = "canceled"
                job["ended_at"] = now()
                _persist_export_job(job)
                return
            download = DOWNLOADS.get(model_id)
            if download is None:
                failed_message = "The source-model download state disappeared. Start the export again."
            elif download.get("status") == "failed":
                failed_message = "Model download failed: " + str(download.get("error") or "unknown download error")
            elif download.get("status") == "complete":
                ready = True
            else:
                percent = max(0, min(100, int(download.get("percent") or 0)))
                job["progress"] = min(12, round(percent * 0.12))
                job["current_stage"] = "Downloading source model · " + str(percent) + "%"
                current_file = str(download.get("current_file") or "")
                if current_file and current_file != last_file:
                    job.setdefault("logs", []).append({"time": now(), "text": "Downloading " + current_file})
                    job["logs"] = job["logs"][-500:]
                    last_file = current_file
                _persist_export_job(job)
        if failed_message:
            with LOCK:
                job = JOBS.get(job_id)
                if job:
                    job["status"] = "failed"
                    job["ended_at"] = now()
                    job["error"] = failed_message
                    job.setdefault("logs", []).append({"time": now(), "text": failed_message})
                    _persist_export_job(job)
            return
        if ready:
            model_path = _resolve_cached_model_path(model_id)
            if model_path is None:
                with LOCK:
                    job = JOBS.get(job_id)
                    if job:
                        job["status"] = "failed"
                        job["ended_at"] = now()
                        job["error"] = "Download completed, but Forge could not resolve a complete model snapshot."
                        job.setdefault("logs", []).append({"time": now(), "text": job["error"]})
                        _persist_export_job(job)
                return
            resolved_command = [str(model_path) if part == "__FORGE_MODEL_PATH__" else part for part in command]
            with LOCK:
                job = JOBS.get(job_id)
                if job is None or job.get("cancel_requested"):
                    return
                job["model_path"] = str(model_path)
                job["progress"] = 12
                job["current_stage"] = "Model downloaded · starting conversion"
                job.setdefault("logs", []).append({"time": now(), "text": "Source model is ready. Starting conversion."})
                _persist_export_job(job)
            start_job(job_id, resolved_command, env)
            return
        time.sleep(1)


@app.post("/api/export")
@fresh_start_guard
def export_model(body: ExportRequest) -> dict[str, Any]:
    metal, message = cached_metal_status()
    if not metal:
        raise HTTPException(503, message)
    if body.format not in {"mlx", "gguf", "huggingface", "ternary", "ternary_mlx"}:
        raise HTTPException(400, "Choose MLX, GGUF, Hugging Face, Forge Ternary, or Ternary + MLX export.")
    if body.continuum_enabled and body.format == "ternary":
        raise HTTPException(400, "Continuum requires a standard inference model. Choose MLX, GGUF, Hugging Face, or Ternary + MLX.")
    if body.format == "huggingface" and not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", body.repo_id or ""):
        raise HTTPException(400, "Enter a Hugging Face repository as account/model.")
    if body.format == "huggingface" and body.destination_path:
        raise HTTPException(400, "For Hugging Face exports, use the destination repository field.")
    if body.format in {"ternary", "ternary_mlx"} and body.ternary_group_size not in {64, 128, 256}:
        raise HTTPException(400, "Ternary group size must be 64, 128, or 256.")
    if body.format in {"ternary", "ternary_mlx"} and not 0.25 <= body.ternary_threshold <= 1.5:
        raise HTTPException(400, "Ternary threshold must be between 0.25 and 1.5.")

    # All standalone conversions and ternary exports need the local MLX toolchain.
    if body.source_type == "base_model" or body.format in {"ternary", "ternary_mlx"}:
        needs = deps.check("mlx_training")
        if not needs["ready"]:
            return dependency_response("mlx_training", needs)

    adapter: Path | None = None
    download_model_id: str | None = None
    if body.source_type == "adapter":
        if not body.adapter_path:
            raise HTTPException(400, "Select a completed local training adapter, or switch the source to Base model.")
        adapter = _local_adapter(body.adapter_path, "mlx")
        run_record = adapter.parent / "run.json"
        if run_record.exists():
            run = json.loads(run_record.read_text(encoding="utf-8"))
            if run.get("compute_target", "local") != "local":
                raise HTTPException(400, "This adapter came from remote CUDA training (a PEFT adapter). Fusing and GGUF export need a local MLX adapter.")
            if run.get("model") and run["model"] != body.model:
                raise HTTPException(400, "This adapter was trained on " + run["model"] + ". Export it with that base model, not " + body.model + ".")
        model_argument = _resolve_model_argument(body.model)
    else:
        cached_path = _resolve_cached_model_path(body.model)
        if cached_path is not None:
            model_argument = str(cached_path)
        else:
            local_model = Path(body.model).expanduser()
            if local_model.is_dir() and (local_model / "config.json").is_file():
                model_argument = str(local_model.resolve())
            elif MODEL_ID_RE.fullmatch(body.model):
                model_argument = "__FORGE_MODEL_PATH__"
                download_model_id = body.model
            else:
                raise HTTPException(400, "Choose a complete cached Hugging Face model, a valid account/model ID, or a local model directory containing config.json.")

    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", body.output_name).strip("-.")[:90] or "forge-export"
    model_metadata = {
        "name": (body.model_name or body.output_name or name).strip(),
        "description": body.model_description or "",
        "author": body.model_author or "",
        "version": body.model_version or "",
        "license": body.model_license or "",
        "pipeline_tag": body.model_pipeline_tag or "",
        "tags": body.model_tags or "",
        "languages": body.model_languages or "",
        "website": body.model_website or "",
        "system_prompt": body.model_system_prompt or "",
        "notes": body.model_card_notes or "",
    }
    export_id = uuid.uuid4().hex[:12]
    env = os.environ.copy()
    if body.format == "huggingface" and body.hf_token:
        env["HF_TOKEN"] = body.hf_token
    export_dir = EXPORTS / export_id
    export_dir.mkdir(parents=True)
    working_output: Path | None = None
    repo_destination = body.repo_id if body.format == "huggingface" else None

    if body.format == "huggingface":
        working_output = export_dir / "converted"
        destination: Path | str = body.repo_id or ""
    else:
        raw_folder = body.destination_path.strip() if body.destination_path else ""
        folder = Path(raw_folder).expanduser() if raw_folder else MODELS
        if not folder.is_absolute():
            folder = ROOT / folder
        try:
            folder = folder.resolve()
            if folder == Path(folder.anchor) or folder == Path.home().resolve():
                raise ValueError("Choose a model subfolder, not the filesystem or home directory.")
            folder.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as exc:
            shutil.rmtree(export_dir, ignore_errors=True)
            raise HTTPException(400, "Could not use the export destination folder: " + str(exc)) from exc

        suffix = ".gguf" if body.format == "gguf" else ""
        destination = folder / (name + "-" + export_id + suffix)
        if body.format == "gguf":
            if destination.exists():
                shutil.rmtree(export_dir, ignore_errors=True)
                raise HTTPException(409, "The GGUF destination already exists.")
            working_output = export_dir / "mlx-converted"
        elif destination.exists() and (body.source_type == "base_model" or not destination.is_dir() or any(destination.iterdir())):
            shutil.rmtree(export_dir, ignore_errors=True)
            raise HTTPException(409, "The export destination already exists and is not empty.")

    if body.source_type == "base_model":
        command = [
            sys.executable, str(ROOT / "direct_export.py"),
            "--model", model_argument,
            "--source-id", body.model,
            "--format", body.format,
            "--save-path", str(destination),
            "--group-size", str(body.ternary_group_size),
            "--threshold", str(body.ternary_threshold),
            "--threshold-mode", body.ternary_threshold_mode,
        ]
        if working_output is not None:
            command += ["--working-path", str(working_output)]
        command.append("--quantize-mlx" if body.mlx_quantize else "--no-quantize-mlx")
        command.append("--preserve-embeddings" if body.ternary_preserve_embeddings else "--no-preserve-embeddings")
        command.append("--preserve-vision" if body.ternary_preserve_vision else "--quantize-vision")
        if body.repo_id:
            command += ["--repo-id", body.repo_id]
    elif body.format in {"ternary", "ternary_mlx"}:
        ternary_destination = Path(destination) / "Ternary" if body.format == "ternary_mlx" else Path(destination)
        command = [
            sys.executable, str(ROOT / "ternary_export.py"),
            "--model", model_argument,
            "--adapter-path", str(adapter),
            "--save-path", str(ternary_destination),
            "--group-size", str(body.ternary_group_size),
            "--threshold", str(body.ternary_threshold),
            "--threshold-mode", body.ternary_threshold_mode,
        ]
        command.append("--preserve-embeddings" if body.ternary_preserve_embeddings else "--no-preserve-embeddings")
        if not body.ternary_preserve_vision:
            command.append("--quantize-vision")
        if body.format == "ternary_mlx":
            command += ["--mlx-output-path", str(Path(destination) / "MLX")]
    else:
        save_path = working_output if working_output is not None else destination
        command = [
            sys.executable, "-m", "mlx_lm", "fuse",
            "--model", model_argument,
            "--adapter-path", str(adapter),
            "--save-path", str(save_path),
        ]
        if body.format == "gguf":
            command += ["--export-gguf", "--gguf-path", str(destination)]
        # Hub publishing happens after Forge writes the custom model card and metadata.

    export_output = str(destination)
    export_record = {
        "id": export_id, "kind": "export", "source_type": body.source_type,
        "format": body.format, "model": body.model,
        "model_path": model_argument if model_argument not in {body.model, "__FORGE_MODEL_PATH__"} else None,
        "status": "queued", "progress": 0,
        "current_stage": "Waiting for source model" if download_model_id else "Queued",
        "output": export_output, "logs": [],
        "destination_path": export_output if body.format != "huggingface" else None,
        "repo_id": repo_destination,
        "working_output": str(working_output) if working_output is not None else None,
        "model_metadata": model_metadata,
        "continuum_enabled": body.continuum_enabled,
        "ternary_group_size": body.ternary_group_size if body.format in {"ternary", "ternary_mlx"} else None,
        "ternary_threshold": body.ternary_threshold if body.format in {"ternary", "ternary_mlx"} else None,
        "ternary_threshold_mode": body.ternary_threshold_mode if body.format in {"ternary", "ternary_mlx"} else None,
        "created_at": now(), "started_at": now(), "started_epoch": time.time(),
    }
    (export_dir / "export.json").write_text(json.dumps(export_record, indent=2), encoding="utf-8")
    with LOCK:
        JOBS[export_id] = dict(export_record)

    if download_model_id:
        with LOCK:
            existing_download = DOWNLOADS.get(download_model_id)
            download_state = dict(existing_download) if existing_download and existing_download.get("status") == "downloading" else None
        if download_state is None:
            try:
                download_state = start_model_download(download_model_id)
            except HTTPException:
                shutil.rmtree(export_dir, ignore_errors=True)
                with LOCK:
                    JOBS.pop(export_id, None)
                raise
        if download_state.get("status") == "complete":
            cached_path = _resolve_cached_model_path(download_model_id)
            if cached_path is None:
                shutil.rmtree(export_dir, ignore_errors=True)
                with LOCK:
                    JOBS.pop(export_id, None)
                raise HTTPException(500, "Download completed, but Forge could not resolve a complete model snapshot.")
            command = [str(cached_path) if part == "__FORGE_MODEL_PATH__" else part for part in command]
            with LOCK:
                JOBS[export_id]["model_path"] = str(cached_path)
                JOBS[export_id]["current_stage"] = "Starting conversion"
        else:
            _start_job_thread(
                export_id,
                _watch_export_download,
                "forge-export-after-download-" + export_id,
                (export_id, download_model_id, command, env),
            )
            return {"id": export_id, "status": "queued", "output": export_output, "format": body.format,
                    "source_type": body.source_type, "download_started": True}

    start_job(export_id, command, env)
    return {"id": export_id, "status": "queued", "output": export_output, "format": body.format,
            "source_type": body.source_type, "download_started": False}


class ExportMetadataUpdate(BaseModel):
    model_name: str = Field(min_length=1, max_length=120)
    model_description: str = Field(default="", max_length=3000)
    model_author: str = Field(default="", max_length=120)
    model_version: str = Field(default="", max_length=80)
    model_license: str = Field(default="", max_length=80)
    model_pipeline_tag: str = Field(default="", max_length=80)
    model_tags: str = Field(default="", max_length=2000)
    model_languages: str = Field(default="", max_length=500)
    model_website: str = Field(default="", max_length=500)
    model_system_prompt: str = Field(default="", max_length=12000)
    model_card_notes: str = Field(default="", max_length=12000)

    @field_validator("model_website")
    @classmethod
    def validate_metadata_website(cls, value: str) -> str:
        if value and not value.startswith(("https://", "http://")):
            raise ValueError("Project URL must begin with https:// or http://.")
        return value


@app.put("/api/exports/{export_id}/metadata")
def update_export_metadata(export_id: str, body: ExportMetadataUpdate) -> dict[str, Any]:
    export_id = safe_id(export_id)
    record_path = EXPORTS / export_id / "export.json"
    if not record_path.is_file():
        raise HTTPException(404, "Export record not found.")
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(500, "Could not read the saved export record.") from exc
    if record.get("kind") != "export" or record.get("status") != "completed":
        raise HTTPException(409, "Metadata can only be edited after an export has completed.")
    metadata = {
        "name": body.model_name,
        "description": body.model_description,
        "author": body.model_author,
        "version": body.model_version,
        "license": body.model_license,
        "pipeline_tag": body.model_pipeline_tag,
        "tags": body.model_tags,
        "languages": body.model_languages,
        "website": body.model_website,
        "system_prompt": body.model_system_prompt,
        "notes": body.model_card_notes,
    }
    export_format = str(record.get("format") or "mlx")
    try:
        from model_metadata import apply_export_metadata
        if export_format == "huggingface":
            repo_id = str(record.get("repo_id") or "")
            if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id):
                raise ValueError("Saved Hugging Face repository ID is invalid.")
            with tempfile.TemporaryDirectory(prefix="forge-metadata-") as temp:
                temp_dir = Path(temp)
                (temp_dir / "config.json").write_text("{}", encoding="utf-8")
                apply_export_metadata(
                    temp_dir, metadata, source_model=record.get("model"),
                    repo_id=repo_id, output_format=export_format,
                    source_type=record.get("source_type") or "base_model",
                )
                try:
                    from huggingface_hub import HfApi
                    api = HfApi()
                    api.upload_file(
                        path_or_fileobj=str(temp_dir / "README.md"),
                        path_in_repo="README.md", repo_id=repo_id,
                        repo_type="model", commit_message="Update Forge model card metadata",
                    )
                    api.upload_file(
                        path_or_fileobj=str(temp_dir / "forge_model_metadata.json"),
                        path_in_repo="forge_model_metadata.json", repo_id=repo_id,
                        repo_type="model", commit_message="Update Forge model metadata",
                    )
                except ImportError as exc:
                    raise RuntimeError("Hugging Face publishing requires huggingface_hub.") from exc
            metadata_result = {"destination": "https://huggingface.co/" + repo_id}
        else:
            target = Path(str(record.get("output") or "")).expanduser().resolve()
            if export_format == "ternary_mlx":
                target = target / "MLX"
            if not target.exists():
                raise FileNotFoundError("The exported model artifact is no longer at its recorded location.")
            metadata_result = apply_export_metadata(
                target, metadata, source_model=record.get("model"),
                output_format=export_format,
                source_type=record.get("source_type") or "base_model",
            )
        record["model_metadata"] = metadata
        record["metadata_updated_at"] = now()
        record["metadata_result"] = metadata_result
        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        with LOCK:
            if export_id in JOBS:
                JOBS[export_id].update({
                    "model_metadata": metadata,
                    "metadata_updated_at": record["metadata_updated_at"],
                    "metadata_result": metadata_result,
                })
        return {"id": export_id, "status": "saved", "metadata": metadata,
                "metadata_result": metadata_result}
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(400, "Could not update export metadata: " + str(exc)) from exc


if (ROOT / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=ROOT / "assets"), name="assets")


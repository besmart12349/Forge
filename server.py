#!/usr/bin/env python3
"""Forge local web harness. Model files and jobs stay on this machine."""
from __future__ import annotations
import csv, importlib.util, json, os, platform, re, select, shlex, shutil, signal, subprocess, sys, tarfile, tempfile, threading, time, uuid, urllib.error, urllib.parse, urllib.request, io, zipfile
from collections import deque
from pathlib import Path
from typing import Any
import psutil
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engines import DEFAULT_OLLAMA, ENGINES, REMOTE_ENGINES, EngineError, remote_engine, test_connection, transformers_status, validate_endpoint

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "forge-data"
DATASETS, RUNS, MODELS, EVALUATIONS, EXPORTS = DATA / "datasets", DATA / "runs", DATA / "models", DATA / "evaluations", DATA / "exports"
for folder in (DATASETS, RUNS, MODELS, EVALUATIONS, EXPORTS): folder.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Forge by Foundation", version="0.2.0")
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

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
THINKING_OPEN = "<thinking>"
THINKING_CLOSE = "</thinking>"
THINK_RE = re.compile(r"<(?:think|thinking)>(.*?)</(?:think|thinking)>", re.DOTALL)


def split_thinking(text: str) -> tuple[str, str]:
    """Split a model response into (thinking, answer).

    Reasoning models (Qwen3, DeepSeek-R1 style) put their chain of thought
    in a <think>...</think> block (some datasets use <thinking>...</thinking>)
    and the final answer after it. An unclosed block means the model is
    still thinking, so the whole tail is thinking and the answer is empty.
    Text before the block, if any, is kept with the answer.
    """
    if not isinstance(text, str) or "<think" not in text:
        return "", text or ""
    match = THINK_RE.search(text)
    if match:
        thinking = match.group(1).strip()
        answer = (text[: match.start()] + text[match.end():]).strip()
        # Removing a mid-sentence block leaves a double space at the seam.
        answer = re.sub(r"[ \t]+", " ", answer)
        return thinking, answer
    for open_tag in (THINK_OPEN, THINKING_OPEN):
        if open_tag in text:
            before, rest = text.split(open_tag, 1)
            thinking = rest.strip()
            return (thinking, before.strip()) if before.strip() else (thinking, "")
    return "", text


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
    """Count <think> usage in a dataset: rows and blocks, plus unclosed blocks.

    Assistant turns in chat rows and completions in prompt/completion rows
    are scanned. Think tags are never stripped or rewritten by Forge: they
    are ordinary assistant text that the model is trained to emit.
    """
    rows_with = blocks = unclosed = 0
    for row in rows:
        texts: list[str] = []
        if isinstance(row.get("messages"), list):
            texts = [message_text(m) for m in row["messages"] if isinstance(m, dict) and m.get("role") == "assistant"]
        elif isinstance(row.get("completion"), str):
            texts = [row["completion"]]
        combined = "\n".join(texts)
        found = len(THINK_RE.findall(combined))
        open_count = combined.count(THINK_OPEN) + combined.count(THINKING_OPEN)
        if open_count:
            rows_with += 1
            blocks += found
        if open_count > found:
            unclosed += open_count - found
    return {"think_rows": rows_with, "think_blocks": blocks, "unclosed_think": unclosed}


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
                else:
                    raise ValueError("Example " + str(i) + ": messages need string content or a list of text/image blocks")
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
    raise ValueError("Expected JSONL with messages, prompt + completion, or text fields.")

def validate_training_mode(training_mode: str, dataset_format: str | None,
                             compute_target: str, fine_tune_type: str,
                             learning_rate: float) -> str | None:
    """Validate a Forge training mode. Returns an error string, or None if ok.

    CPT (continued pretraining) is loss on raw text, not instruction tuning:
    it teaches a base model a new domain, code style, or vocabulary before
    SFT. It therefore requires a text dataset and local MLX in Forge, and a
    full fine-tune at a high learning rate is rejected because it is the
    fastest way to catastrophically forget the base model.
    """
    if training_mode not in {"sft", "cpt"}:
        return "Choose SFT or CPT training mode."
    if training_mode != "cpt":
        return None
    if dataset_format != "text":
        return ("CPT requires a text dataset (JSONL with a text field, or TXT). "
                "Chat and prompt/completion datasets are for SFT.")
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
            rows = [json.loads(line) for line in train_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            return validate_rows(rows)[0]
        except Exception:
            return None
    return None


def think_stats_for(dataset_dir: Path) -> dict[str, int]:
    """Return think stats for a stored dataset, or zeros if it cannot be read."""
    train_file = dataset_dir / "train.jsonl"
    if not train_file.exists():
        return {"think_rows": 0, "think_blocks": 0, "unclosed_think": 0}
    try:
        rows = [json.loads(line) for line in train_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    except Exception:
        return {"think_rows": 0, "think_blocks": 0, "unclosed_think": 0}
    return think_stats(rows)


def vision_stats_for(dataset_dir: Path) -> dict[str, int]:
    """Return vision stats for a stored dataset, or zeros if it cannot be read."""
    train_file = dataset_dir / "train.jsonl"
    if not train_file.exists():
        return {"vision_rows": 0, "image_refs": 0, "url_images": 0, "local_images": 0}
    try:
        rows = [json.loads(line) for line in train_file.read_text(encoding="utf-8").splitlines() if line.strip()]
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
    """Write normalized vision rows to out_dir/filename and resolve their images.

    Local image references are copied from the dataset folder into
    out_dir/images/ (rejecting paths that escape the dataset folder), and
    http(s) references are downloaded there (20 MB cap each). References
    are rewritten to images/<basename> so the trainer reads one folder.
    Returns (rows written, images resolved). Raises ValueError on a bad
    reference, missing file, or failed download.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, str] = {}
    used_names: set[str] = set()
    images_count = 0

    def unique_name(name: str) -> str:
        # Two different folders can hold the same basename (images/a/cat.jpg
        # and images/b/cat.jpg). Flattening to basename alone would make the
        # second overwrite the first and train on the wrong image.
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
    for row in rows:
        normalized = normalize_vision_row(row)
        new_refs: list[str] = []
        for ref in normalized.get("images", []):
            if ref in resolved:
                new_refs.append(resolved[ref])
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
                candidate = (dataset_dir / ref).resolve()
                if not str(candidate).startswith(str(dataset_dir.resolve()) + os.sep):
                    raise ValueError("Image path escapes the dataset folder: " + ref)
                if not candidate.exists() or candidate.suffix.lower() not in IMAGE_EXTS:
                    raise ValueError("Image not found in the dataset folder, or unsupported type: " + ref)
                target = images_dir / unique_name(candidate.name)
                if candidate != target:
                    shutil.copyfile(candidate, target)
            resolved[ref] = "images/" + target.name
            new_refs.append(resolved[ref])
            images_count += 1
        if new_refs:
            normalized = {**normalized, "images": new_refs}
        out_rows.append(normalized)
    with (out_dir / filename).open("w", encoding="utf-8") as out:
        for row in out_rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(out_rows), images_count


def validate_reasoning_training(dataset_format: str | None, stats: dict[str, int]) -> str | None:
    """Validate a reasoning-training run. Returns an error string, or None if ok.

    Reasoning training is SFT on chat data whose assistant turns contain
    <think> blocks. mlx-lm needs no special flag for this: the think block
    is part of the assistant response, so it gets loss like the rest of the
    answer, and the trained model learns to emit <think>...</think> before
    answering. It is rejected for CPT (raw text, no assistant turns) and
    for datasets with no think rows at all, because that would just be
    ordinary SFT under a reasoning label.
    """
    if dataset_format != "chat":
        return "Reasoning training needs a chat dataset (messages with assistant turns). CPT text and prompt/completion data cannot carry <think> rows."
    if stats.get("think_rows", 0) == 0:
        return "Reasoning training needs a dataset with <think> rows. Upload chat data whose assistant turns contain <think>...</think> blocks first."
    return None


def cpt_text_stats(dataset_dir: Path) -> tuple[int, float] | None:
    """Return (row count, mean text length) for a text dataset, or None."""
    train_file = dataset_dir / "train.jsonl"
    if not train_file.exists():
        return None
    lengths = []
    try:
        for line in train_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text")
            if isinstance(text, str) and text.strip():
                lengths.append(len(text.strip()))
    except Exception:
        return None
    if not lengths:
        return None
    return len(lengths), sum(lengths) / len(lengths)


def chunk_cpt_rows(rows: list[dict[str, Any]], max_seq_length: int) -> list[dict[str, Any]]:
    """Split raw-text documents into manageable examples before MLX tokenizes them.

    mlx-lm treats each JSONL line as one example and truncates examples to the
    configured sequence length. Chunking here avoids silently training only on
    the beginning of a long document. The character target is an approximation
    because token-to-character ratios vary across tokenizers and languages.
    """
    max_chars = max(256, min(int(max_seq_length) * 2, 32768))
    chunks: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows, 1):
        value = row.get("text")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"CPT example {row_index}: text must not be empty.")
        remaining = value.strip()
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
                chunks.append({**row, "text": part})
            remaining = remaining[cut:].strip()
        if remaining:
            chunks.append({**row, "text": remaining})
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

def cached_models() -> list[str]:
    found: set[str] = set()
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    if cache.exists():
        found.update(p.name.removeprefix("models--").replace("--", "/") for p in cache.glob("models--*--*"))
    return sorted(found)

def start_job(job_id: str, command: list[str], env: dict[str, str] | None = None, input_data: str | None = None) -> None:
    def work() -> None:
        with LOCK:
            if JOBS[job_id].get("cancel_requested"):
                return
            JOBS[job_id]["status"] = "running"
            JOBS[job_id]["started_at"] = now()
            label = "benchmark evaluation" if JOBS[job_id].get("kind") == "evaluation" else "MLX process"
            JOBS[job_id]["logs"].append({"time": now(), "text": "Starting " + label + "…"})
        try:
            process = subprocess.Popen(command, cwd=ROOT, env=env or os.environ.copy(), stdin=subprocess.PIPE if input_data is not None else None, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1, start_new_session=True)
            with LOCK:
                PROCESSES[job_id] = process
                JOBS[job_id]["pid"] = process.pid
                if JOBS[job_id].get("cancel_requested"):
                    os.killpg(process.pid, signal.SIGTERM)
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
                    stage = re.search(r"FORGE_PROGRESS\s+(\d{1,3})\s+(.+)", line)
                    if stage:
                        job["progress"] = min(99, max(0, int(stage.group(1))))
                        job["current_stage"] = stage.group(2).strip()
                    match = re.search(r"(?:Iter|Step)\s*[:#]?\s*(\d+)", line, re.I)
                    if match and job.get("iterations"):
                        job["step"] = int(match.group(1))
                        total_match = re.search(r"(?:Iter|Step)\s*[:#]?\s*\d+\s*/\s*(\d+)", line, re.I)
                        if total_match:
                            job["iterations"] = int(total_match.group(1))
                        job["progress"] = min(99, round(100 * job["step"] / job["iterations"]))
                    loss = re.search(r"(?:Train|Val(?:idation)?)\s+loss\s*[:=]?\s*([0-9.]+)", line, re.I)
                    if loss:
                        job["loss"] = loss.group(1)
                    speed = re.search(r"([0-9.]+)\s*tokens?/sec", line, re.I)
                    if speed:
                        job["tokens_per_second"] = float(speed.group(1))
                    result_match = re.search(r"FORGE_RESULT\s+(\{.*\})", line)
                    if result_match:
                        try:
                            job["results"] = json.loads(result_match.group(1))
                        except json.JSONDecodeError:
                            pass
                    peak = re.search(r"(?:peak\s+)?memory\s*[:=]\s*([0-9.]+)\s*(GB|GiB|MB|MiB)", line, re.I)
                    if peak:
                        job["peak_memory"] = peak.group(1) + " " + peak.group(2)
            code = process.wait()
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
                job["logs"].append({"time": now(), "text": "Process finished with exit code " + str(code)})
                if job.get("kind") in {"training", "evaluation", "export"}:
                    record_path = (RUNS / job_id / "run.json") if job.get("kind") == "training" else (EVALUATIONS / job_id / "evaluation.json") if job.get("kind") == "evaluation" else (EXPORTS / job_id / "export.json")
                    if record_path.exists():
                        record = json.loads(record_path.read_text(encoding="utf-8"))
                        for key in ("status", "progress", "step", "loss", "current_stage", "ended_at", "error"):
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
                record_path = (RUNS / job_id / "run.json") if kind == "training" else (EVALUATIONS / job_id / "evaluation.json") if kind == "evaluation" else None
                if record_path and record_path.exists():
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                    record.update(status="failed", error=str(exc), ended_at=JOBS[job_id]["ended_at"])
                    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    threading.Thread(target=work, name="forge-" + job_id, daemon=True).start()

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
            if JOBS[job_id].get("cancel_requested"):
                os.killpg(process.pid, signal.SIGTERM)
        assert process.stdout is not None
        for raw in process.stdout:
            line = raw.rstrip()
            if line:
                add_log(line)
                remote_pid = re.search(r"FORGE_REMOTE_PID=(\d+)", line)
                if remote_pid:
                    with LOCK:
                        JOBS[job_id]["remote_pid"] = int(remote_pid.group(1))
                match = re.search(r"(?:step|steps|iteration|iter)\s*[:#]?\s*(\d+)", line, re.I)
                if match:
                    with LOCK:
                        job = JOBS[job_id]
                        job["step"] = int(match.group(1))
                        job["progress"] = min(99, round(100 * job["step"] / job["iterations"]))
                loss = re.search(r"loss\s*[=:]\s*([0-9.]+)", line, re.I)
                if loss:
                    with LOCK:
                        JOBS[job_id]["loss"] = loss.group(1)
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
            else:
                job["error"] = job["logs"][-1]["text"] if job["logs"] else "Remote training failed."
            record_path = run_dir / "run.json"
            if record_path.exists():
                record = json.loads(record_path.read_text(encoding="utf-8"))
                for key in ("status", "progress", "step", "loss", "ended_at", "error"):
                    if key in job:
                        record[key] = job[key]
                record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    threading.Thread(target=work, name="forge-ssh-" + job_id, daemon=True).start()

class TrainRequest(BaseModel):
    model: str = Field(min_length=2, max_length=240)
    dataset_id: str = ""
    dataset_ids: list[str] | None = None
    iterations: int = Field(default=300, ge=1, le=100000)
    learning_rate: float = Field(default=0.0001, gt=0, le=1)
    batch_size: int = Field(default=2, ge=1, le=128)
    fine_tune_type: str = "lora"
    training_mode: str = "sft"
    reasoning_training: bool = False
    max_seq_length: int | None = Field(default=None, ge=128, le=16384)
    save_every: int | None = Field(default=None, ge=1, le=100000)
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

class ChatRequest(BaseModel):
    model: str = Field(min_length=2, max_length=240)
    message: str = Field(min_length=1, max_length=20000)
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

class ExportRequest(BaseModel):
    model: str = Field(min_length=2, max_length=240)
    adapter_path: str = Field(min_length=1, max_length=500)
    format: str
    output_name: str = Field(default="forge-export", min_length=1, max_length=100)
    repo_id: str | None = None
    hf_token: str | None = None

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
    adapter_path: str | None = None
    endpoint: str | None = None
    api_key: str | None = None
    max_samples: int = Field(default=100, ge=1, le=50000)
    cost_limit: float = Field(default=0.5, ge=0, le=100)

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
    os.execv(sys.executable, [
        sys.executable, "-m", "uvicorn", "server:app",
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

@app.get("/api/status")
def status() -> dict[str, Any]:
    metal, message = cached_metal_status()
    return {"app": "Forge by Foundation", "version": app.version, "instanceId": SERVER_INSTANCE_ID, "platform": platform.system() + " · " + platform.machine(), "mlxInstalled": importlib.util.find_spec("mlx_lm") is not None, "metalAvailable": metal, "message": message, "dataPath": str(DATA), "modelCount": len(cached_models())}

@app.get("/api/models")
def models() -> dict[str, Any]:
    items = cached_models()
    if DEFAULT_MODEL not in items:
        items.insert(0, DEFAULT_MODEL)
    return {"models": items}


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
    think = {"think_rows": 0, "think_blocks": 0, "unclosed_think": 0}
    vision = {"vision_rows": 0, "image_refs": 0, "url_images": 0, "local_images": 0}
    with out_path.open("w", encoding="utf-8") as out:
        for row in rows_iter:
            if not isinstance(row, dict):
                raise ValueError("Dataset must contain JSON objects.")
            row_kind, row_fields = validate_rows([row])
            if kind is None:
                kind, fields = row_kind, row_fields
            elif row_kind != kind:
                raise ValueError("Dataset mixes formats: first rows are " + str(kind) + " but a later row is " + str(row_kind) + ". Upload one format per dataset, or train on several datasets together.")
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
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


def csv_dicts(path: Path) -> Any:
    """Yield row dicts from a CSV file, using its header to pick the format."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV needs prompt/response columns, or a text column.")
        keys = {str(k).lower(): k for k in reader.fieldnames}
        q = next((keys[k] for k in ("prompt", "input", "question") if k in keys), None)
        a = next((keys[k] for k in ("completion", "output", "response", "answer") if k in keys), None)
        if q and a:
            for row in reader:
                yield {"prompt": row[q], "completion": row[a]}
        elif "text" in keys:
            for row in reader:
                yield {"text": row[keys["text"]]}
        else:
            raise ValueError("CSV needs prompt/response columns, or a text column.")


@app.post("/api/datasets")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = Path(file.filename or "dataset.jsonl").name
    ext = Path(filename).suffix.lower()
    if ext not in {".jsonl", ".json", ".csv", ".txt", ".zip"}:
        raise HTTPException(415, "Upload JSONL, JSON, CSV, TXT, or a ZIP bundle (train.jsonl + images/).")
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
            elif ext == ".jsonl":
                with tmp_path.open("r", encoding="utf-8-sig") as handle:
                    count, kind, fields, stats, vstats = write_validated_rows(jsonl_dicts(handle), folder / "train.jsonl")
            elif ext == ".txt":
                # A TXT file is a raw-text corpus, not one example per line:
                # one document, chunked later at CPT train time.
                text = tmp_path.read_text(encoding="utf-8-sig")
                rows = [{"text": text.strip()}] if text.strip() else []
                if not rows:
                    raise ValueError("The dataset has no examples.")
                kind, fields = validate_rows(rows)
                with (folder / "train.jsonl").open("w", encoding="utf-8") as out:
                    for row in rows:
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                count = len(rows)
                stats = think_stats(rows)
                vstats = vision_stats(rows)
            elif ext == ".csv":
                count, kind, fields, stats, vstats = write_validated_rows(csv_dicts(tmp_path), folder / "train.jsonl")
            else:
                text = tmp_path.read_text(encoding="utf-8-sig")
                parsed = json.loads(text)
                rows = parsed if isinstance(parsed, list) else parsed.get("data", [parsed])
                if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                    raise ValueError("Dataset must contain JSON objects.")
                kind, fields = validate_rows(rows)
                with (folder / "train.jsonl").open("w", encoding="utf-8") as out:
                    for row in rows:
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                count = len(rows)
                stats = think_stats(rows)
                vstats = vision_stats(rows)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, AttributeError, zipfile.BadZipFile) as exc:
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(422, str(exc)) from exc
        except OSError as exc:
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(507, "Could not store the dataset (disk full?): " + str(exc)) from exc
        record = {"id": dataset_id, "name": filename, "examples": count, "format": kind, "fields": fields, "bytes": size, "created_at": now(),
                  "think_rows": stats["think_rows"], "think_blocks": stats["think_blocks"],
                  "vision_rows": vstats["vision_rows"], "image_refs": vstats["image_refs"]}
        (folder / "dataset.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        return record
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

@app.post("/api/train")
def train(body: TrainRequest) -> dict[str, Any]:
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
    if len(known_formats) > 1:
        raise HTTPException(400, "Multiple datasets must share one format to train together (got " + ", ".join(known_formats) + ").")
    combined_format = known_formats[0] if known_formats else None
    if body.fine_tune_type not in {"lora", "dora", "full"}:
        raise HTTPException(400, "Choose LoRA, DoRA, or full fine-tuning.")
    cpt_error = validate_training_mode(body.training_mode, combined_format,
                                        body.compute_target, body.fine_tune_type, body.learning_rate)
    if cpt_error:
        raise HTTPException(400, cpt_error)
    controls_error = validate_training_controls(body.num_layers, body.validation_fraction, body.compute_target)
    if controls_error:
        raise HTTPException(400, controls_error)
    think = {"think_rows": 0, "think_blocks": 0, "unclosed_think": 0}
    for d in dataset_dirs:
        stats = think_stats_for(d)
        think["think_rows"] += stats["think_rows"]
        think["think_blocks"] += stats["think_blocks"]
        think["unclosed_think"] += stats["unclosed_think"]
    if body.reasoning_training:
        reasoning_error = validate_reasoning_training(combined_format, think)
        if reasoning_error:
            raise HTTPException(400, reasoning_error)
    vstats = {"vision_rows": 0, "image_refs": 0, "url_images": 0, "local_images": 0}
    for d in dataset_dirs:
        stats = vision_stats_for(d)
        for key in vstats:
            vstats[key] += stats[key]
    is_vision = vstats["vision_rows"] > 0
    if is_vision and body.training_mode == "cpt":
        raise HTTPException(400, "Vision datasets need SFT, not CPT: CPT trains on raw text with no image turns.")
    if is_vision and body.compute_target == "local" and body.fine_tune_type != "lora":
        raise HTTPException(400, "Vision training on MLX uses LoRA in Forge.")
    if is_vision and body.compute_target == "local":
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
        if unsupported:
            raise HTTPException(400, "Vision training on MLX does not support " + ", ".join(unsupported) + " in Forge yet; unset them or train on remote CUDA.")
    if body.training_mode == "cpt" and all(cpt_text_stats(d) is None for d in dataset_dirs):
        raise HTTPException(400, "CPT needs a readable text dataset with at least one non-empty text row.")
    if body.compute_target not in {"local", "ssh_cuda"}:
        raise HTTPException(400, "Choose local MLX or remote SSH GPU compute.")
    if body.compute_target == "local":
        metal, message = cached_metal_status()
        if not metal:
            raise HTTPException(503, message)
        if is_vision and importlib.util.find_spec("mlx_vlm.train") is None:
            raise HTTPException(503, "Vision training needs the mlx-vlm training extra on this Mac: pip install \"mlx-vlm[train]\".")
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
    if body.resume_run_id:
        parent = safe_id(body.resume_run_id)
        parent_record = RUNS / parent / "run.json"
        if not parent_record.exists():
            raise HTTPException(404, "The selected checkpoint run does not exist.")
        parent_data = json.loads(parent_record.read_text(encoding="utf-8"))
        if parent_data.get("compute_target", "local") != body.compute_target:
            raise HTTPException(400, "Continue from a checkpoint created on the same compute target.")
        parent_adapter = RUNS / parent / "adapters"
        if body.compute_target == "local":
            resume_file = parent_adapter / "adapters.safetensors"
        else:
            resume_file = parent_adapter
        if not resume_file.exists():
            raise HTTPException(404, "The selected run has no saved adapter checkpoint.")
    run_id = uuid.uuid4().hex[:12]
    run_dir = RUNS / run_id
    adapter_dir = run_dir / "adapters"
    run_dir.mkdir(parents=True)
    # Validation split: mlx-lm reads valid.jsonl from the same data folder,
    # so a split run gets its own copy of the data folder instead of writing
    # valid.jsonl into the shared dataset folder (which would change every
    # later run on that dataset).
    data_dir = dataset_dir
    train_examples = valid_examples = None
    cpt_rows: list[dict[str, Any]] | None = None
    if body.training_mode == "cpt":
        try:
            source_rows: list[dict[str, Any]] = []
            for d in dataset_dirs:
                source_rows += [json.loads(line) for line in (d / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            cpt_rows = chunk_cpt_rows(source_rows, body.max_seq_length or 2048)
        except (ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(400, "Could not prepare CPT text: " + str(exc)) from exc
    if multi:
        # Combined rows, in the order the datasets were given. A
        # multi-dataset run always uses a run-specific data folder, never a
        # shared dataset folder. Vision rows keep their own dataset folder
        # so their images resolve correctly.
        data_dir = run_dir / "data"
        data_dir.mkdir(parents=True)
        try:
            if is_vision:
                pairs: list[tuple[dict[str, Any], Path]] = []
                for d in dataset_dirs:
                    for line in (d / "train.jsonl").read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            pairs.append((json.loads(line), d))
                vision_state: dict[str, Any] = {"resolved": {}, "used_names": set()}
                if body.validation_fraction > 0:
                    train_pairs, valid_pairs = split_rows(pairs, body.validation_fraction, body.seed)
                    prepare_vision_data_pairs(train_pairs, data_dir, "train.jsonl", vision_state)
                    prepare_vision_data_pairs(valid_pairs, data_dir, "valid.jsonl", vision_state)
                    train_examples, valid_examples = len(train_pairs), len(valid_pairs)
                else:
                    train_examples, _ = prepare_vision_data_pairs(pairs, data_dir, "train.jsonl", vision_state)
            else:
                combined_rows = cpt_rows if cpt_rows is not None else [json.loads(line) for d in dataset_dirs for line in (d / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
                if body.validation_fraction > 0:
                    train_rows, valid_rows = split_rows(combined_rows, body.validation_fraction, body.seed)
                    with (data_dir / "train.jsonl").open("w", encoding="utf-8") as out:
                        for row in train_rows:
                            out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    with (data_dir / "valid.jsonl").open("w", encoding="utf-8") as out:
                        for row in valid_rows:
                            out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    train_examples, valid_examples = len(train_rows), len(valid_rows)
                else:
                    with (data_dir / "train.jsonl").open("w", encoding="utf-8") as out:
                        for row in combined_rows:
                            out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    train_examples = len(combined_rows)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    elif body.validation_fraction > 0:
        try:
            rows = cpt_rows if cpt_rows is not None else [json.loads(line) for line in (dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            train_rows, valid_rows = split_rows(rows, body.validation_fraction, body.seed)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        data_dir = run_dir / "data"
        data_dir.mkdir(parents=True)
        if is_vision:
            try:
                prepare_vision_data(train_rows, dataset_dir, data_dir, "train.jsonl")
                prepare_vision_data(valid_rows, dataset_dir, data_dir, "valid.jsonl")
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        else:
            with (data_dir / "train.jsonl").open("w", encoding="utf-8") as out:
                for row in train_rows:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
            with (data_dir / "valid.jsonl").open("w", encoding="utf-8") as out:
                for row in valid_rows:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        train_examples, valid_examples = len(train_rows), len(valid_rows)
    elif cpt_rows is not None:
        # CPT always uses a private run-specific dataset folder so chunking
        # never mutates the uploaded dataset shared by other runs.
        data_dir = run_dir / "data"
        data_dir.mkdir(parents=True)
        with (data_dir / "train.jsonl").open("w", encoding="utf-8") as out:
            for row in cpt_rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        train_examples = len(cpt_rows)
    elif is_vision:
        # Vision runs always use a run-specific data folder: rows are
        # normalized to messages + images, and images are copied in, so
        # the shared dataset folder is never rewritten.
        try:
            all_rows = [json.loads(line) for line in (dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            data_dir = run_dir / "data"
            train_examples, _ = prepare_vision_data(all_rows, dataset_dir, data_dir, "train.jsonl")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    if is_vision and body.compute_target == "local":
        # mlx-vlm training: SFT on completions, LoRA adapter to a file.
        # Only flags shown in mlx-vlm's own training examples are passed;
        # unknown flags would fail the run on the Mac instead of training.
        command = [sys.executable, "-m", "mlx_vlm.train", "--model", body.model, "--data", str(data_dir),
                   "--iters", str(body.iterations), "--learning-rate", str(body.learning_rate),
                   "--batch-size", str(body.batch_size),
                   "--adapter-file", str(adapter_dir / "adapters.safetensors"), "--train-on-completions"]
    else:
        command = [sys.executable, "-m", "mlx_lm", "lora", "--model", body.model, "--train", "--data", str(data_dir), "--iters", str(body.iterations), "--learning-rate", str(body.learning_rate), "--batch-size", str(body.batch_size), "--fine-tune-type", body.fine_tune_type, "--adapter-path", str(adapter_dir), "--steps-per-report", str(body.steps_per_report)]
    if not (is_vision and body.compute_target == "local"):
        # mlx-lm flags do not apply to the mlx-vlm training command above.
        if body.save_every:
            command += ["--save-every", str(body.save_every)]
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
        # A longer context is the CPT default.
        command += ["--max-seq-length", str(body.max_seq_length or 2048)]
        if body.fine_tune_type == "full":
            # Full fine-tuning on a 24 GB Mac is the memory-critical case;
            # gradient checkpointing trades compute for activation memory.
            command += ["--grad-checkpoint"]
    elif body.max_seq_length:
        command += ["--max-seq-length", str(body.max_seq_length)]
    if not (is_vision and body.compute_target == "local"):
        if body.grad_checkpoint and "--grad-checkpoint" not in command:
            command += ["--grad-checkpoint"]
        if body.resume_run_id and body.compute_target == "local":
            command += ["--resume-adapter-file", str(resume_file)]
    effective_num_layers = body.num_layers if body.num_layers is not None else (-1 if body.fine_tune_type == "full" else None)
    effective_grad_checkpoint = body.grad_checkpoint or (body.training_mode == "cpt" and body.fine_tune_type == "full")
    meta = {"id": run_id, "model": body.model, "dataset_id": dataset_id, "dataset_ids": dataset_ids, "iterations": body.iterations, "learning_rate": body.learning_rate, "batch_size": body.batch_size, "fine_tune_type": body.fine_tune_type, "training_mode": body.training_mode, "reasoning_training": body.reasoning_training, "think_rows": think["think_rows"], "think_blocks": think["think_blocks"], "vision_rows": vstats["vision_rows"], "image_refs": vstats["image_refs"], "max_seq_length": body.max_seq_length or (2048 if body.training_mode == "cpt" else None), "save_every": body.save_every, "steps_per_report": body.steps_per_report, "seed": body.seed, "num_layers": effective_num_layers, "grad_checkpoint": effective_grad_checkpoint, "validation_fraction": body.validation_fraction, "steps_per_eval": body.steps_per_eval, "train_examples": train_examples, "valid_examples": valid_examples, "adapter_path": str(adapter_dir), "compute_target": body.compute_target, "status": "queued", "created_at": now()}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with LOCK:
        JOBS[run_id] = {**meta, "kind": "training", "status": "queued", "progress": 0, "step": 0, "loss": None, "logs": []}
    if body.compute_target == "ssh_cuda":
        with LOCK:
            JOBS[run_id]["remote_host"] = body.ssh_host
        start_remote_job(run_id, body, data_dir, run_dir, adapter_dir)
    else:
        start_job(run_id, command)
    return {"id": run_id, "status": "queued", "adapter_path": str(adapter_dir)}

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
        return {"jobs": sorted(items, key=lambda item: item.get("started_at", item.get("created_at", "")), reverse=True)}

@app.post("/api/evaluations")
def create_evaluation(body: EvaluationRequest) -> dict[str, Any]:
    supported_benchmarks = {"arc_challenge", "hellaswag", "gsm8k", "mmlu", "gpqa_diamond", "swebench_lite", "swebench_verified"}
    if body.benchmark not in supported_benchmarks:
        raise HTTPException(400, "Choose a supported evaluation: ARC, HellaSwag, GSM8K, MMLU, GPQA Diamond, or SWE-bench.")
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
        _local_adapter(body.adapter_path)
    if body.runtime == "transformers" and body.benchmark.startswith("swebench_"):
        raise HTTPException(400, "SWE-bench runs need MLX, Ollama, or an OpenAI-compatible endpoint. The Transformers engine is not supported for agent runs yet.")
    if body.benchmark.startswith("swebench_"):
        if importlib.util.find_spec("minisweagent") is None or importlib.util.find_spec("swebench") is None:
            raise HTTPException(503, "SWE-bench needs the optional agent and grading packages. Restart Forge to install its expanded requirements.")
        if not (Path(sys.prefix) / "bin" / "mini-extra").is_file() and not shutil.which("mini-extra"):
            raise HTTPException(503, "SWE-bench agent runner is missing. Restart Forge to install its expanded requirements.")
        if not shutil.which("docker"):
            raise HTTPException(503, "SWE-bench needs Docker Desktop installed and running on this Mac.")
        try:
            docker = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True, text=True, timeout=10)
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise HTTPException(503, "Could not check Docker: " + str(exc)) from exc
        if docker.returncode:
            raise HTTPException(503, "Docker Desktop is not ready: " + tail_error(docker.stderr or docker.stdout))
        free_gb = shutil.disk_usage(DATA).free / (1024 ** 3)
        if free_gb < 120:
            raise HTTPException(507, "SWE-bench recommends at least 120 GB of free storage for its Docker image cache. This Mac currently has " + str(round(free_gb)) + " GB free.")
    eval_id = uuid.uuid4().hex[:12]
    folder = EVALUATIONS / eval_id
    folder.mkdir(parents=True)
    meta = {"id": eval_id, "kind": "evaluation", "benchmark": body.benchmark, "model": body.model, "runtime": body.runtime, "adapter_path": body.adapter_path if body.runtime in {"mlx", "transformers"} else None, "max_samples": body.max_samples, "cost_limit": body.cost_limit, "status": "queued", "progress": 0, "step": 0, "iterations": body.max_samples, "created_at": now(), "logs": []}
    (folder / "evaluation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with LOCK:
        JOBS[eval_id] = meta
    request_data = {"id": eval_id, "benchmark": body.benchmark, "model": body.model, "runtime": body.runtime, "adapter_path": (str(_local_adapter(body.adapter_path)) if body.adapter_path else None) if body.runtime in {"mlx", "transformers"} else None, "endpoint": body.endpoint, "api_key": body.api_key, "max_samples": body.max_samples, "cost_limit": body.cost_limit, "output": str(folder / "evaluation.json")}
    start_job(eval_id, [sys.executable, str(ROOT / "benchmark_eval.py")], input_data=json.dumps(request_data))
    return {"id": eval_id, "status": "queued"}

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
    if process and body.action in {"pause", "resume", "cancel"}:
        sig = {"pause": signal.SIGSTOP, "resume": signal.SIGCONT, "cancel": signal.SIGTERM}[body.action] if platform.system() != "Windows" else None
        remote_pid = job.get("remote_pid") if job.get("compute_target") == "ssh_cuda" else None
        remote_host = job.get("remote_host")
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
            return dict(JOBS[job_id])
    meta = RUNS / job_id / "run.json"
    if meta.exists():
        return json.loads(meta.read_text(encoding="utf-8"))
    evaluation = EVALUATIONS / job_id / "evaluation.json"
    if evaluation.exists():
        return json.loads(evaluation.read_text(encoding="utf-8"))
    raise HTTPException(404, "Job not found.")

def _local_adapter(adapter_path: str | None) -> Path | None:
    if not adapter_path:
        return None
    adapter = Path(adapter_path).expanduser().resolve()
    if not adapter.is_relative_to(RUNS.resolve()) or not adapter.exists():
        raise HTTPException(400, "Adapter path must be a Forge run output.")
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
            text = engine.generate(messages, max_tokens=body.max_tokens, temperature=body.temperature, top_p=body.top_p, repetition_penalty=body.repetition_penalty, image=body.image)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except EngineError as exc:
            raise HTTPException(502, str(exc)) from exc
        thinking, answer = split_thinking(text)
        return {"response": text, "thinking": thinking, "answer": answer, "model": body.model, "runtime": body.runtime}
    _local_ready(body.runtime)
    adapter = _local_adapter(body.adapter_path)
    request_data = {"runtime": body.runtime, "model": body.model, "message": body.message, "system": body.system, "image": body.image, "adapter_path": str(adapter) if adapter else None, "max_tokens": body.max_tokens, "temperature": body.temperature, "top_p": body.top_p, "repetition_penalty": body.repetition_penalty}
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
        try:
            if body.runtime in REMOTE_ENGINES:
                messages = ([{"role": "system", "content": body.system}] if body.system else []) + [{"role": "user", "content": body.message}]
                engine = remote_engine(body.runtime, body.endpoint, body.model, body.api_key)
                for delta in engine.generate_stream(messages, max_tokens=body.max_tokens, temperature=body.temperature, top_p=body.top_p, repetition_penalty=body.repetition_penalty, image=body.image):
                    if delta:
                        full += delta
                        yield "data: " + json.dumps({"delta": delta}, ensure_ascii=False) + "\n\n"
            else:
                _local_ready(body.runtime)
                adapter = _local_adapter(body.adapter_path)
                request_data = {"runtime": body.runtime, "model": body.model, "message": body.message, "system": body.system, "image": body.image, "adapter_path": str(adapter) if adapter else None, "max_tokens": body.max_tokens, "temperature": body.temperature, "top_p": body.top_p, "repetition_penalty": body.repetition_penalty}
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
                    proc.stdin.write(json.dumps(request_data))
                    proc.stdin.close()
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
                        if chunk.get("delta"):
                            full += chunk["delta"]
                            yield "data: " + json.dumps({"delta": chunk["delta"]}, ensure_ascii=False) + "\n\n"
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    raise HTTPException(504, "Inference timed out after 15 minutes.")
                finally:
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
        yield "data: " + json.dumps({"done": True, "thinking": thinking, "answer": answer, "response": full}, ensure_ascii=False) + "\n\n"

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
    if body.format not in {"mlx", "gguf", "huggingface"}:
        raise HTTPException(400, "Choose MLX, GGUF, or Hugging Face export.")
    adapter = Path(body.adapter_path).expanduser().resolve()
    if not adapter.is_relative_to(RUNS.resolve()) or not adapter.exists():
        raise HTTPException(400, "Adapter path must be an existing Forge run output.")
    if body.format == "huggingface" and not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", body.repo_id or ""):
        raise HTTPException(400, "Enter a Hugging Face repository as account/model.")
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", body.output_name).strip("-.")[:90] or "forge-export"
    export_id = uuid.uuid4().hex[:12]
    destination = MODELS / (name + "-" + export_id)
    command = [sys.executable, "-m", "mlx_lm", "fuse", "--model", body.model, "--adapter-path", str(adapter), "--save-path", str(destination)]
    env = os.environ.copy()
    if body.format == "gguf":
        command += ["--export-gguf", "--gguf-path", str(MODELS / (name + "-" + export_id + ".gguf"))]
    elif body.format == "huggingface":
        command += ["--upload-repo", body.repo_id]
        if body.hf_token:
            env["HF_TOKEN"] = body.hf_token
    export_dir = EXPORTS / export_id
    export_dir.mkdir(parents=True)
    export_record = {"id": export_id, "kind": "export", "format": body.format, "model": body.model, "status": "queued", "progress": 0, "output": str(destination), "logs": [], "created_at": now()}
    (export_dir / "export.json").write_text(json.dumps(export_record, indent=2), encoding="utf-8")
    with LOCK:
        JOBS[export_id] = dict(export_record)
    start_job(export_id, command, env)
    return {"id": export_id, "status": "queued", "output": str(destination), "format": body.format}

if (ROOT / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=ROOT / "assets"), name="assets")


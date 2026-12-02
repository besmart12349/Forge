#!/usr/bin/env python3
"""Local vision helpers for Forge chat (MLX-VLM on Apple silicon).

Chat images arrive as a data URL, an http(s) URL, or a local path. They
are materialized to a temp file because mlx-vlm takes image paths, not
data URLs. mlx-vlm's generate signature has changed across versions, so
the current (prompt, image) order is tried first and the legacy
(image, prompt) order second, instead of failing on one guess.
"""
import base64
import os
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Any


_VISION_LOCK = threading.RLock()
_VISION_CACHE: dict[str, Any] = {"key": None, "model": None, "processor": None}


def _load_vision_model(model_id: str, adapter_path: str | None):
    """Keep one MLX-VLM model resident for a whole benchmark suite."""
    from mlx_vlm import load

    key = model_id + "|" + (adapter_path or "")
    with _VISION_LOCK:
        if _VISION_CACHE["key"] == key:
            return _VISION_CACHE["model"], _VISION_CACHE["processor"]
        model, processor = load(model_id, adapter_path=adapter_path)
        _VISION_CACHE.update(key=key, model=model, processor=processor)
        return model, processor


def save_chat_image(image: str) -> tuple[Path, bool]:
    """Materialize a chat image to a path. Returns (path, is_temporary).

    Temporary files must be removed by the caller once generation ends.
    Local paths are returned as-is and are not temporary.
    """
    if image.startswith("data:") and "," in image:
        header, data = image.split(",", 1)
        ext = ".png"
        if "jpeg" in header or "jpg" in header:
            ext = ".jpg"
        elif "webp" in header:
            ext = ".webp"
        elif "gif" in header:
            ext = ".gif"
        fd, path = tempfile.mkstemp(suffix=ext)
        with os.fdopen(fd, "wb") as out:
            out.write(base64.b64decode(data))
        return Path(path), True
    if image.startswith("http://") or image.startswith("https://"):
        with urllib.request.urlopen(image, timeout=30) as response:
            data = response.read(20 * 1024 * 1024 + 1)
        fd, path = tempfile.mkstemp(suffix=".png")
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        return Path(path), True
    return Path(image), False


def _discard(path: Path, temporary: bool) -> None:
    if temporary:
        path.unlink(missing_ok=True)


def mlx_vision_generate(model_id: str, adapter_path: str | None, messages: list[dict], image: str, max_tokens: int, temperature: float, top_p: float) -> str:
    from mlx_vlm import apply_chat_template, generate

    path, temporary = save_chat_image(image)
    try:
        model, processor = _load_vision_model(model_id, adapter_path)
        prompt = apply_chat_template(processor, model.config, messages, num_images=1)
        try:
            return generate(model, processor, prompt, str(path), max_tokens=max_tokens, temperature=temperature, verbose=False)
        except TypeError:
            # mlx-vlm changed its (prompt, image) argument order between releases.
            return generate(model, processor, str(path), prompt, max_tokens=max_tokens, temperature=temperature, verbose=False)
    finally:
        _discard(path, temporary)


def mlx_vision_stream(model_id: str, adapter_path: str | None, messages: list[dict], image: str, max_tokens: int, temperature: float, top_p: float):
    """Yield text deltas from an MLX vision model.

    Falls back to one non-streaming chunk only when this mlx-vlm build has no
    stream_generate. Once any text has streamed, an error is raised instead of
    falling back, so the reply is never emitted twice.
    """
    from mlx_vlm import apply_chat_template

    path, temporary = save_chat_image(image)
    try:
        try:
            from mlx_vlm import stream_generate
        except ImportError:
            stream_generate = None
        if stream_generate is None:
            yield mlx_vision_generate(model_id, adapter_path, messages, image, max_tokens, temperature, top_p)
            return
        model, processor = _load_vision_model(model_id, adapter_path)
        prompt = apply_chat_template(processor, model.config, messages, num_images=1)
        for chunk in stream_generate(model, processor, prompt, str(path), max_tokens=max_tokens, temperature=temperature, verbose=False):
            text = getattr(chunk, "text", "") or ""
            if text:
                yield text
    finally:
        _discard(path, temporary)

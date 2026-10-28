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
import urllib.request
from pathlib import Path


def save_chat_image(image: str) -> Path:
    """Materialize a chat image to a temp file and return its path."""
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
        return Path(path)
    if image.startswith("http://") or image.startswith("https://"):
        with urllib.request.urlopen(image, timeout=30) as response:
            data = response.read(20 * 1024 * 1024 + 1)
        fd, path = tempfile.mkstemp(suffix=".png")
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        return Path(path)
    return Path(image)


def mlx_vision_generate(model_id: str, adapter_path: str | None, messages: list[dict], image: str, max_tokens: int, temperature: float, top_p: float) -> str:
    from mlx_vlm import apply_chat_template, generate, load

    path = save_chat_image(image)
    model, processor = load(model_id, adapter_path=adapter_path)
    prompt = apply_chat_template(processor, model.config, messages, num_images=1)
    try:
        return generate(model, processor, prompt, str(path), max_tokens=max_tokens, temperature=temperature, verbose=False)
    except TypeError:
        return generate(model, processor, str(path), prompt, max_tokens=max_tokens, temperature=temperature, verbose=False)


def mlx_vision_stream(model_id: str, adapter_path: str | None, messages: list[dict], image: str, max_tokens: int, temperature: float, top_p: float):
    """Yield text deltas from an MLX vision model, falling back to one chunk."""
    from mlx_vlm import apply_chat_template, load

    path = save_chat_image(image)
    model, processor = load(model_id, adapter_path=adapter_path)
    prompt = apply_chat_template(processor, model.config, messages, num_images=1)
    try:
        from mlx_vlm import stream_generate

        for chunk in stream_generate(model, processor, prompt, str(path), max_tokens=max_tokens, temperature=temperature, verbose=False):
            text = getattr(chunk, "text", "") or ""
            if text:
                yield text
        return
    except (ImportError, AttributeError, TypeError):
        pass
    yield mlx_vision_generate(model_id, adapter_path, messages, image, max_tokens, temperature, top_p)

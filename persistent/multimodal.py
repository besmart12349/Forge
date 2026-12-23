"""Safe multimodal input normalization and durable attachment references for Continuum.

Continuum transports text, image, audio, and timestamped video-frame inputs. Media
payloads are kept out of task/checkpoint JSON; Perseverance tasks store opaque,
validated references and hydrate them only when calling the configured provider.
"""
from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import re
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import default_home

TASK_MESSAGES_PREFIX = "CONTINUUM_MULTIMODAL_TASK_V1\n"
MAX_TEXT_CHARS = 12000
MAX_CONTENT_BLOCKS = 160
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_TOTAL_MEDIA_BYTES = 64 * 1024 * 1024
MAX_VIDEO_FRAMES = 60
MAX_VIDEO_SECONDS = 60.0

IMAGE_MIME_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}
AUDIO_FORMATS = {"wav", "mp3", "m4a", "flac", "ogg", "webm"}
MIME_EXTENSIONS = {
    "image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp",
    "image/gif": ".gif", "audio/wav": ".wav", "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a", "audio/flac": ".flac", "audio/ogg": ".ogg",
    "audio/webm": ".webm",
}
AUDIO_MIME_FORMATS = {
    "audio/wav": "wav", "audio/mpeg": "mp3", "audio/mp4": "m4a",
    "audio/flac": "flac", "audio/ogg": "ogg", "audio/webm": "webm",
}
MEDIA_ID_RE = re.compile(r"^[0-9a-f]{32}$")
DATA_URI_RE = re.compile(r"^data:([a-zA-Z0-9.+-]+/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=]+)$", re.DOTALL)


class MultimodalInputError(ValueError):
    """Raised when multimodal input is malformed or exceeds a safety limit."""


class MediaStore:
    """Private local storage for media that must survive a Perseverance handoff."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root is not None else default_home() / "media"
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            self.root.chmod(0o700)
        except OSError:
            pass

    def save(self, kind: str, mime_type: str, payload: bytes, audio_format: str | None = None) -> dict[str, Any]:
        if not isinstance(kind, str) or kind not in ("image", "audio"):
            raise MultimodalInputError("Media kind must be image or audio.")
        if kind == "image":
            if not isinstance(mime_type, str) or mime_type not in IMAGE_MIME_TYPES:
                raise MultimodalInputError("Unsupported image media type: " + str(mime_type))
            if audio_format is not None:
                raise MultimodalInputError("Image attachments cannot declare an audio format.")
        else:
            expected_format = AUDIO_MIME_FORMATS.get(mime_type) if isinstance(mime_type, str) else None
            if expected_format is None or audio_format != expected_format:
                raise MultimodalInputError("Audio MIME type and format must describe the same encoding.")
        limit = MAX_IMAGE_BYTES if kind == "image" else MAX_AUDIO_BYTES
        if not payload or len(payload) > limit:
            raise MultimodalInputError("Media attachment is empty or exceeds its size limit.")
        media_id = uuid.uuid4().hex
        ext = MIME_EXTENSIONS.get(mime_type, mimetypes.guess_extension(mime_type) or ".bin")
        target = self.root / (media_id + ext)
        try:
            with target.open("xb") as handle:
                handle.write(payload)
            target.chmod(0o600)
        except OSError as exc:
            target.unlink(missing_ok=True)
            raise MultimodalInputError("Could not securely store the media attachment: " + str(exc)) from exc
        reference = {
            "type": "continuum_media_ref",
            "media_id": media_id,
            "kind": kind,
            "mime_type": mime_type,
        }
        if audio_format:
            reference["format"] = audio_format
        return reference

    def read(self, reference: dict[str, Any]) -> bytes:
        media_id = reference.get("media_id")
        kind = reference.get("kind")
        mime_type = reference.get("mime_type")
        if not isinstance(media_id, str) or not MEDIA_ID_RE.fullmatch(media_id):
            raise MultimodalInputError("Invalid Continuum media reference.")
        if not isinstance(kind, str) or kind not in ("image", "audio"):
            raise MultimodalInputError("Invalid Continuum media type.")
        allowed_mimes = IMAGE_MIME_TYPES if kind == "image" else {
            "audio/wav", "audio/mpeg", "audio/mp4", "audio/flac", "audio/ogg", "audio/webm"
        }
        if not isinstance(mime_type, str) or mime_type not in allowed_mimes:
            raise MultimodalInputError("Invalid Continuum media MIME type.")
        if kind == "audio" and reference.get("format") != AUDIO_MIME_FORMATS[mime_type]:
            raise MultimodalInputError("Invalid Continuum audio format for its MIME type.")
        if kind == "image" and reference.get("format") is not None:
            raise MultimodalInputError("Image media references cannot declare an audio format.")
        matches = list(self.root.glob(media_id + ".*"))
        if len(matches) != 1:
            raise MultimodalInputError("Continuum media attachment is missing or ambiguous.")
        target = matches[0]
        try:
            target.resolve().relative_to(self.root.resolve())
            payload = target.read_bytes()
        except (OSError, ValueError) as exc:
            raise MultimodalInputError("Could not read the stored media attachment.") from exc
        limit = MAX_IMAGE_BYTES if kind == "image" else MAX_AUDIO_BYTES
        if not payload or len(payload) > limit:
            raise MultimodalInputError("Stored media attachment failed its size check.")
        return payload


def _decode_base64(value: Any, limit: int, label: str) -> bytes:
    if not isinstance(value, str) or not value:
        raise MultimodalInputError(label + " payload must be a non-empty base64 string.")
    if len(value) > ((limit + 2) // 3) * 4 + 8:
        raise MultimodalInputError(label + " attachment exceeds its size limit.")
    try:
        payload = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MultimodalInputError(label + " payload is not valid base64.") from exc
    if not payload or len(payload) > limit:
        raise MultimodalInputError(label + " attachment is empty or exceeds its size limit.")
    return payload


def _image_data_url(value: Any, *, require_data: bool) -> tuple[str, bytes | None, str | None]:
    if not isinstance(value, str) or not value:
        raise MultimodalInputError("Image URL must be a non-empty string.")
    match = DATA_URI_RE.fullmatch(value)
    if match:
        mime_type = match.group(1).lower()
        if mime_type not in IMAGE_MIME_TYPES:
            raise MultimodalInputError("Unsupported image MIME type: " + mime_type)
        payload = _decode_base64(match.group(2), MAX_IMAGE_BYTES, "Image")
        return value, payload, mime_type
    parsed = urlparse(value)
    if not require_data and parsed.scheme == "https" and parsed.netloc:
        return value, None, None
    raise MultimodalInputError(
        "Durable tasks require uploaded image data URLs. HTTPS image URLs are allowed only for one-shot requests, not durable tasks."
    )


def _timestamp_seconds(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = float(value)
    elif isinstance(value, str):
        raw = value.strip()
        try:
            if raw.count(":") == 2:
                hours, minutes, seconds_part = raw.split(":")
                seconds = int(hours) * 3600 + int(minutes) * 60 + float(seconds_part)
            else:
                seconds = float(raw.removesuffix("s"))
        except ValueError as exc:
            raise MultimodalInputError("Video-frame timestamps must be seconds or HH:MM:SS.mmm.") from exc
    else:
        raise MultimodalInputError("Video-frame timestamp must be numeric or a timestamp string.")
    if seconds < 0 or seconds > MAX_VIDEO_SECONDS:
        raise MultimodalInputError("Gemma 4 video input is limited to 60 seconds.")
    return seconds


def normalize_content(
    content: Any,
    *,
    persist_media: bool = False,
    store: MediaStore | None = None,
) -> str | list[dict[str, Any]]:
    """Validate OpenAI-style multimodal content and optionally persist binary inputs."""
    if isinstance(content, str):
        if not content.strip() or len(content) > MAX_TEXT_CHARS:
            raise MultimodalInputError("Message text must contain 1–12000 characters.")
        return content
    if not isinstance(content, list) or not content or len(content) > MAX_CONTENT_BLOCKS:
        raise MultimodalInputError("Multimodal content must contain 1–160 content blocks.")

    media_store = store or MediaStore()
    normalized: list[dict[str, Any]] = []
    total_bytes = 0
    video_frames = 0
    last_video_timestamp = -1.0

    def save_or_url(kind: str, payload: bytes | None, mime_type: str, data_url: str | None = None,
                    audio_format: str | None = None) -> dict[str, Any]:
        nonlocal total_bytes
        if payload is not None:
            total_bytes += len(payload)
            if total_bytes > MAX_TOTAL_MEDIA_BYTES:
                raise MultimodalInputError("Combined media attachments exceed 64 MiB.")
        if persist_media:
            if payload is None:
                raise MultimodalInputError("Durable tasks require uploaded media data, not remote media URLs.")
            return media_store.save(kind, mime_type, payload, audio_format)
        if kind == "image":
            return {"type": "image_url", "image_url": {"url": data_url}}
        encoded = base64.b64encode(payload or b"").decode("ascii")
        return {"type": "input_audio", "input_audio": {"data": encoded, "format": audio_format}}

    for index, block in enumerate(content):
        if not isinstance(block, dict):
            raise MultimodalInputError("Content block " + str(index) + " must be an object.")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str) or len(text) > MAX_TEXT_CHARS:
                raise MultimodalInputError("Text content blocks must contain at most 12000 characters.")
            normalized.append({"type": "text", "text": text})
        elif kind == "image_url":
            image = block.get("image_url")
            if not isinstance(image, dict):
                raise MultimodalInputError("image_url blocks need an image_url object.")
            data_url, payload, mime_type = _image_data_url(image.get("url"), require_data=persist_media)
            if mime_type is None:
                normalized.append({"type": "image_url", "image_url": {
                    "url": data_url, **({"detail": image["detail"]} if image.get("detail") in {"auto", "low", "high"} else {}),
                }})
            else:
                reference = save_or_url("image", payload, mime_type, data_url)
                if persist_media:
                    normalized.append(reference)
                else:
                    normalized.append({"type": "image_url", "image_url": {
                        "url": data_url, **({"detail": image["detail"]} if image.get("detail") in {"auto", "low", "high"} else {}),
                    }})
        elif kind == "input_audio":
            audio = block.get("input_audio")
            if not isinstance(audio, dict):
                raise MultimodalInputError("input_audio blocks need an input_audio object.")
            audio_format = str(audio.get("format") or "").lower()
            if audio_format not in AUDIO_FORMATS:
                raise MultimodalInputError("Audio format must be wav, mp3, m4a, flac, ogg, or webm.")
            payload = _decode_base64(audio.get("data"), MAX_AUDIO_BYTES, "Audio")
            reference = save_or_url("audio", payload, "audio/" + {
                "wav": "wav", "mp3": "mpeg", "m4a": "mp4", "flac": "flac",
                "ogg": "ogg", "webm": "webm",
            }[audio_format], audio_format=audio_format)
            if persist_media:
                normalized.append(reference)
            else:
                normalized.append({"type": "input_audio", "input_audio": {
                    "data": base64.b64encode(payload).decode("ascii"), "format": audio_format,
                }})
        elif kind == "video_frame":
            video_frames += 1
            if video_frames > MAX_VIDEO_FRAMES:
                raise MultimodalInputError("Video input is limited to 60 frames (approximately one frame per second).")
            timestamp = _timestamp_seconds(block.get("timestamp"))
            if timestamp <= last_video_timestamp:
                raise MultimodalInputError("Video frame timestamps must be strictly increasing.")
            if last_video_timestamp >= 0 and timestamp - last_video_timestamp < 1.0:
                raise MultimodalInputError("Gemma 4 video input is limited to approximately one frame per second.")
            last_video_timestamp = timestamp
            image = block.get("image_url") or block.get("image")
            if isinstance(image, str):
                image = {"url": image}
            if not isinstance(image, dict):
                raise MultimodalInputError("Video frames need an image_url data URL.")
            data_url, payload, mime_type = _image_data_url(image.get("url"), require_data=True)
            normalized.append({"type": "text", "text": "[Video frame at " + format(timestamp, ".3f") + " seconds]"})
            reference = save_or_url("image", payload, str(mime_type), data_url)
            if persist_media:
                normalized.append(reference)
            else:
                normalized.append({"type": "image_url", "image_url": {"url": data_url}})
        else:
            raise MultimodalInputError(
                "Unsupported content block type. Use text, image_url, input_audio, or timestamped video_frame blocks."
            )
    return normalized


def normalize_messages(messages: list[dict[str, Any]], *, persist_media: bool = False,
                       store: MediaStore | None = None) -> list[dict[str, Any]]:
    if not isinstance(messages, list) or not messages or len(messages) > 40:
        raise MultimodalInputError("Messages must contain 1–40 items.")
    result = []
    for item in messages:
        if not isinstance(item, dict) or item.get("role") not in {"system", "developer", "user", "assistant"}:
            raise MultimodalInputError("Messages must use system, developer, user, or assistant roles.")
        content = normalize_content(item.get("content"), persist_media=persist_media, store=store)
        if item["role"] in {"system", "developer"} and not isinstance(content, str):
            raise MultimodalInputError("System and developer instructions must be text-only.")
        result.append({"role": item["role"], "content": content})
    return result


def content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str)
        )
    return ""


def encode_task_messages(messages: list[dict[str, Any]]) -> str:
    return TASK_MESSAGES_PREFIX + json.dumps(
        {"version": 1, "messages": messages},
        ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    )


def decode_task_messages(prompt: str) -> list[dict[str, Any]] | None:
    if not isinstance(prompt, str) or not prompt.startswith(TASK_MESSAGES_PREFIX):
        return None
    try:
        value = json.loads(prompt[len(TASK_MESSAGES_PREFIX):])
    except (TypeError, ValueError) as exc:
        raise MultimodalInputError("Stored Continuum multimodal task input is damaged.") from exc
    if not isinstance(value, dict) or value.get("version") != 1 or not isinstance(value.get("messages"), list):
        raise MultimodalInputError("Stored Continuum multimodal task input has an unsupported schema.")
    return value["messages"]


def materialize_content_references(content: Any, store: MediaStore | None = None) -> Any:
    if not isinstance(content, list):
        return content
    media_store = store or MediaStore()
    result = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "continuum_media_ref":
            result.append(block)
            continue
        payload = media_store.read(block)
        encoded = base64.b64encode(payload).decode("ascii")
        if block["kind"] == "image":
            result.append({"type": "image_url", "image_url": {
                "url": "data:" + block["mime_type"] + ";base64," + encoded,
            }})
        else:
            result.append({"type": "input_audio", "input_audio": {
                "data": encoded, "format": block["format"],
            }})
    return result


def materialize_messages(messages: list[dict[str, Any]], store: MediaStore | None = None) -> list[dict[str, Any]]:
    return [
        {**item, "content": materialize_content_references(item.get("content"), store)}
        for item in messages
    ]

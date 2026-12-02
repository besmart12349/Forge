"""Reasoning-aware dataset handling and model-template controls for Forge.

The module deliberately preserves source message fields and tags. It does not
rewrite a model family's reasoning tokens into another family's token format.
"""
from __future__ import annotations

import math
import random
import re
from typing import Any

REASONING_EFFORTS = ("auto", "low", "medium", "high", "ultra")
REASONING_EMPHASIS = ("preserve", "low", "medium", "high", "ultra")

# Each emphasis level has a target share and a per-example duplication ceiling.
# Rebalancing is bounded to reduce overfitting when a corpus has few reasoning
# examples. The manifest reports the achieved share, not just the selected goal.
EMPHASIS_PROFILES = {
    "preserve": {"target": None, "max_copies": 1},
    "low": {"target": 0.20, "max_copies": 2},
    "medium": {"target": 0.35, "max_copies": 3},
    "high": {"target": 0.50, "max_copies": 4},
    "ultra": {"target": 0.65, "max_copies": 6},
}

_THINK_BLOCK_RE = re.compile(r"<(?:think|thinking)>(.*?)</(?:think|thinking)>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<(?:think|thinking)>", re.IGNORECASE)
_REASONING_FIELDS = ("reasoning_content", "analysis", "reasoning", "thinking")
_REASONING_CHANNELS = {"analysis", "reasoning", "thinking", "thought"}


def _plain_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(
            str(block.get("text", ""))
            for block in value
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _assistant_reasoning_texts(message: dict[str, Any]) -> list[str]:
    if str(message.get("role", "")).lower() != "assistant":
        return []
    texts = [
        value.strip()
        for field in _REASONING_FIELDS
        if isinstance((value := message.get(field)), str) and value.strip()
    ]
    channel = str(message.get("channel") or message.get("type") or "").lower()
    content = _plain_text(message.get("content"))
    if channel in _REASONING_CHANNELS and content.strip():
        texts.append(content.strip())
    if _THINK_OPEN_RE.search(content):
        texts.append(content)
    return texts


def row_has_reasoning(row: Any) -> bool:
    """Return True only when a training row pairs reasoning with an answer.

    Analysis-only rows are counted for diagnostics but are never duplicated
    for emphasis: repeating them would teach the model to continue thinking
    without reinforcing the final-answer behavior.
    """
    if not isinstance(row, dict):
        return False
    stats = reasoning_stats([row])
    return stats["reasoning_answer_rows"] > 0


def reasoning_stats(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count inline think tags and structured reasoning metadata without changing rows."""
    think_rows = think_blocks = unclosed_think = reasoning_rows = reasoning_blocks = reasoning_answer_rows = 0
    for row in rows:
        has_structured = False
        texts: list[str] = []
        answer_texts: list[str] = []

        if isinstance(row.get("messages"), list):
            for message in row["messages"]:
                if not isinstance(message, dict) or str(message.get("role", "")).lower() != "assistant":
                    continue
                content = _plain_text(message.get("content"))
                channel = str(message.get("channel") or message.get("type") or "").lower()
                if content:
                    texts.append(content)
                    if channel not in _REASONING_CHANNELS:
                        answer_texts.append(content)
                for field in _REASONING_FIELDS:
                    value = message.get(field)
                    if isinstance(value, str) and value.strip():
                        has_structured = True
                        texts.append(value)
                if channel in _REASONING_CHANNELS and content.strip():
                    has_structured = True
            for field in _REASONING_FIELDS:
                value = row.get(field)
                if isinstance(value, str) and value.strip():
                    has_structured = True
                    texts.append(value)
        else:
            for key in ("text", "completion", *_REASONING_FIELDS, "assistant"):
                value = row.get(key)
                if isinstance(value, str) and value.strip():
                    texts.append(value)
                    if key in _REASONING_FIELDS:
                        has_structured = True
                    elif key in ("text", "completion", "assistant"):
                        answer_texts.append(value)

        combined = "\n".join(texts)
        row_tag_count = len(_THINK_BLOCK_RE.findall(combined))
        row_open_count = len(_THINK_OPEN_RE.findall(combined))
        if row_open_count:
            think_rows += 1
            think_blocks += row_tag_count
            if row_open_count > row_tag_count:
                unclosed_think += row_open_count - row_tag_count

        if row_tag_count or row_open_count or has_structured:
            reasoning_rows += 1
            reasoning_blocks += max(1, row_tag_count)
            answer_after_trace = any(
                _THINK_BLOCK_RE.sub("", text).split("<think>", 1)[0].strip()
                and not _THINK_OPEN_RE.fullmatch(_THINK_BLOCK_RE.sub("", text).strip())
                for text in answer_texts
            )
            if answer_after_trace or (has_structured and any(text.strip() for text in answer_texts)):
                reasoning_answer_rows += 1

    return {
        "think_rows": think_rows,
        "think_blocks": think_blocks,
        "unclosed_think": unclosed_think,
        "reasoning_rows": reasoning_rows,
        "reasoning_blocks": reasoning_blocks,
        "reasoning_answer_rows": reasoning_answer_rows,
    }


def validate_reasoning_emphasis(rows: list[dict[str, Any]], emphasis: str) -> str | None:
    if emphasis not in REASONING_EMPHASIS:
        return "Choose Preserve, Low, Medium, High, or Ultra reasoning emphasis."
    if emphasis == "preserve":
        return None
    stats = reasoning_stats(rows)
    if stats["unclosed_think"]:
        return "Reasoning data contains unclosed <think> blocks. Close every reasoning block before training."
    if stats["reasoning_rows"] == 0:
        return "The selected reasoning emphasis needs examples with <think> blocks, reasoning_content, or an assistant analysis channel."
    if stats["reasoning_answer_rows"] == 0:
        return "Reasoning examples must include a final assistant answer as well as the reasoning trace. Analysis-only examples are not sufficient."
    return None


def apply_reasoning_emphasis(
    items: list[Any],
    emphasis: str,
    seed: int | None = None,
) -> tuple[list[Any], dict[str, int]]:
    """Boundedly oversample reasoning examples while preserving source rows verbatim.

    Items may be raw rows or (row, source_folder) pairs used by vision
    training. Only the training split should be passed here; validation data
    must never be augmented.
    """
    if emphasis not in EMPHASIS_PROFILES:
        raise ValueError("Unknown reasoning emphasis: " + str(emphasis))
    rows = [item[0] if isinstance(item, tuple) and item and isinstance(item[0], dict) else item for item in items]
    reasoning_items = [item for item, row in zip(items, rows) if row_has_reasoning(row)]
    source_count = len(items)
    source_reasoning = len(reasoning_items)
    extra: list[Any] = []
    profile = EMPHASIS_PROFILES[emphasis]
    target = profile["target"]

    if target is not None and source_count and source_reasoning:
        needed = max(0, math.ceil((target * source_count - source_reasoning) / (1 - target)))
        max_extra = source_reasoning * (profile["max_copies"] - 1)
        extra_count = min(needed, max_extra)
        rng = random.Random(0 if seed is None else seed)
        extra = [reasoning_items[rng.randrange(source_reasoning)] for _ in range(extra_count)]

    result = list(items) + extra
    if extra:
        random.Random(0 if seed is None else seed).shuffle(result)
    weighted_reasoning = source_reasoning + len(extra)
    achieved = weighted_reasoning / len(result) if result else 0.0
    return result, {
        "reasoning_source_rows": source_reasoning,
        "reasoning_added_rows": len(extra),
        "reasoning_train_rows": weighted_reasoning,
        "reasoning_train_examples": len(result),
        "reasoning_train_percent": round(100 * achieved, 2),
    }


def normalize_structured_reasoning_rows(items: list[Any]) -> tuple[list[Any], int]:
    """Move top-level reasoning fields into assistant messages for SFT loaders.

    MLX-LM and Transformers chat datasets pass message dictionaries through
    their tokenizer templates. The prompt/completion and QA loaders, however,
    construct messages from only their standard text fields. For those rows,
    move an explicit top-level reasoning field into the assistant message so
    a compatible chat template has a chance to render it. Uploaded rows are
    never modified; new row dictionaries are returned for the run-specific
    training split only.
    """
    normalized: list[Any] = []
    changed = 0
    for item in items:
        is_pair = isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], dict)
        row = item[0] if is_pair else item
        if not isinstance(row, dict):
            normalized.append(item)
            continue
        reasoning_values = [
            row.get(key).strip() for key in _REASONING_FIELDS
            if isinstance(row.get(key), str) and row.get(key).strip()
        ]
        reasoning = "\n\n".join(dict.fromkeys(reasoning_values)) or None
        if isinstance(row.get("messages"), list):
            if not reasoning:
                normalized.append(item)
                continue
            messages = [dict(message) for message in row["messages"] if isinstance(message, dict)]
            assistant_indices = [index for index, message in enumerate(messages)
                                 if str(message.get("role", "")).lower() == "assistant"]
            if assistant_indices:
                assistant = messages[assistant_indices[-1]]
                existing = next(
                    (assistant.get(key).strip() for key in _REASONING_FIELDS
                     if isinstance(assistant.get(key), str) and assistant.get(key).strip()),
                    "",
                )
                if reasoning not in existing:
                    assistant["reasoning_content"] = (existing + "\n\n" + reasoning).strip() if existing else reasoning
            else:
                messages.append({"role": "assistant", "reasoning_content": reasoning, "content": ""})
            converted = {key: value for key, value in row.items() if key not in _REASONING_FIELDS}
            converted["messages"] = messages
            normalized.append((converted, item[1]) if is_pair else converted)
            changed += 1
            continue
        if not reasoning:
            normalized.append(item)
            continue

        messages: list[dict[str, Any]] | None = None
        if isinstance(row.get("prompt"), str) and isinstance(row.get("completion"), str):
            messages = [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "reasoning_content": reasoning, "content": row["completion"]},
            ]
        elif isinstance(row.get("user"), str) and isinstance(row.get("assistant"), str):
            messages = [
                {"role": "user", "content": row["user"]},
                {"role": "assistant", "reasoning_content": reasoning, "content": row["assistant"]},
            ]

        if messages is None:
            normalized.append(item)
            continue
        converted = {key: value for key, value in row.items()
                     if key not in {"prompt", "completion", "user", "assistant", *_REASONING_FIELDS}}
        converted["messages"] = messages
        normalized.append((converted, item[1]) if is_pair else converted)
        changed += 1

    return normalized, changed


def _template_source(owner: Any) -> str:
    template = getattr(owner, "chat_template", None)
    if isinstance(template, dict):
        return "\n".join(str(value) for value in template.values() if value)
    if isinstance(template, str):
        return template
    # MLX-LM's TokenizerWrapper may hold a compiled chat-template callable
    # instead of exposing the original Jinja source. Its thinking kwarg is
    # the authoritative signal for the supported on/off control.
    return ""


def _fallback_prompt(messages: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        str(message.get("role", "user")).capitalize() + ": " + _plain_text(message.get("content"))
        for message in messages
    ) + "\n\nAssistant:"


def format_chat_prompt(
    owner: Any,
    messages: list[dict[str, Any]],
    reasoning_effort: str = "auto",
) -> tuple[str, dict[str, Any]]:
    """Apply a model chat template and only set controls the template declares.

    Templates with a reasoning_effort variable receive low/medium/high.
    Ultra maps to high for templates following the common three-level scale.
    Templates exposing only enable_thinking receive a boolean on/off control;
    they cannot distinguish medium, high, and ultra. Unsupported templates are
    left untouched and reported as unsupported rather than being prompt-hacked.
    """
    if reasoning_effort not in REASONING_EFFORTS:
        raise ValueError("Choose Auto, Low, Medium, High, or Ultra reasoning effort.")
    apply_template = getattr(owner, "apply_chat_template", None)
    template = _template_source(owner)
    mlx_thinking_kwarg = getattr(owner, "_thinking_kwarg", None)
    if not callable(apply_template):
        return _fallback_prompt(messages), {
            "requested": reasoning_effort, "applied": "auto", "supported": False,
            "control": "none", "note": "This runtime has no chat template; model defaults are unchanged.",
        }

    kwargs: dict[str, Any] = {}
    control = "none"
    applied = "auto"
    note = "The model's chat-template defaults are in use."
    if reasoning_effort != "auto" and isinstance(mlx_thinking_kwarg, str) and mlx_thinking_kwarg:
        kwargs[mlx_thinking_kwarg] = reasoning_effort != "low"
        applied = "on" if reasoning_effort != "low" else "off"
        control = mlx_thinking_kwarg
        note = "This MLX tokenizer exposes a thinking on/off switch; Medium, High, and Ultra all enable thinking."
    elif reasoning_effort != "auto" and "reasoning_effort" in template:
        applied = "high" if reasoning_effort == "ultra" else reasoning_effort
        kwargs["reasoning_effort"] = applied
        control = "reasoning_effort"
        note = (
            "Ultra maps to High for this template's supported effort scale."
            if reasoning_effort == "ultra" else "Reasoning effort was passed to the model's chat template."
        )
    elif reasoning_effort != "auto" and "enable_thinking" in template:
        enabled = reasoning_effort != "low"
        kwargs["enable_thinking"] = enabled
        applied = "on" if enabled else "off"
        control = "enable_thinking"
        note = (
            "This template supports thinking on/off only; Medium, High, and Ultra all enable thinking, not distinct effort levels."
            if enabled else "This template supports thinking on/off only; Low disables its thinking block."
        )
    elif reasoning_effort != "auto" and "enable_thinking" not in template:
        note = "This model's template does not expose a reasoning-effort or thinking toggle; its default behavior is unchanged."

    try:
        prompt = apply_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
        return str(prompt), {
            "requested": reasoning_effort, "applied": applied,
            "supported": control != "none" or reasoning_effort == "auto",
            "control": control, "note": note,
        }
    except (TypeError, ValueError, KeyError):
        if kwargs:
            prompt = apply_template(messages, tokenize=False, add_generation_prompt=True)
            return str(prompt), {
                "requested": reasoning_effort, "applied": "auto", "supported": False,
                "control": "none", "note": "The installed tokenizer rejected the effort setting; the model's default template was used.",
            }
        raise

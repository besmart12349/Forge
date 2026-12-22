"""Task clock, duration parsing, and Continuum autonomy contract."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# A work window must be an instruction about how long to work. "A trip for 3 days" or
# "fasting for 48 hours" describes the subject and must not create a deadline.
_DURATION = re.compile(
    r"(?:\b(?:work(?:ing)?|keep (?:working|going)|continue|research(?:ing)?|run(?:ning)?|iterate|investigate)\b"
    r"[^.!?\n]{0,80}?\bfor|\b(?:spend|spending|timebox(?:ed)?|time-box(?:ed)?|budget(?:ed)?(?:\s+of)?)|^\s*for)\s+"
    r"(?P<amount>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)\b",
    re.IGNORECASE,
)


def parse_requested_duration(prompt: str) -> int | None:
    """Extract an explicit numeric work duration; never guess from vague wording."""
    matches = list(_DURATION.finditer(prompt or ""))
    if not matches:
        return None
    match = matches[-1]
    amount = float(match.group("amount"))
    unit = match.group("unit").lower()
    multiplier = 1 if unit.startswith(("s", "sec")) else 60 if unit.startswith(("m", "min")) else 3600 if unit.startswith(("h", "hr")) else 86400
    seconds = int(amount * multiplier)
    return seconds if 60 <= seconds <= 7 * 86400 else None


def _parse_utc_timestamp(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def task_clock(task: dict[str, Any], now: datetime | None = None, timezone_name: str = "UTC") -> dict[str, Any]:
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    started_raw = task.get("started_at") or task.get("created_at")
    started = _parse_utc_timestamp(started_raw) if started_raw else current
    elapsed = max(0, int((current - started).total_seconds()))
    duration = task.get("requested_duration_seconds")
    deadline_raw = task.get("deadline_at")
    deadline = _parse_utc_timestamp(deadline_raw) if deadline_raw else (
        started + timedelta(seconds=duration) if duration else None
    )
    remaining = max(0, int((deadline - current).total_seconds())) if deadline else None
    effective_timezone = timezone_name or "UTC"
    try:
        local_zone = ZoneInfo(effective_timezone)
    except (ZoneInfoNotFoundError, ValueError):
        effective_timezone = "UTC"
        local_zone = ZoneInfo("UTC")
    local_now = current.astimezone(local_zone)
    return {
        "timezone": effective_timezone,
        "now_local": local_now.isoformat(timespec="seconds"),
        "now_utc": current.isoformat(timespec="seconds"),
        "started_at_local": started.astimezone(local_zone).isoformat(timespec="seconds"),
        "started_at_utc": started.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": elapsed,
        "elapsed_human": _human(elapsed),
        "requested_duration_seconds": duration,
        "requested_duration_human": _human(duration) if duration else None,
        "deadline_local": deadline.astimezone(local_zone).isoformat(timespec="seconds") if deadline else None,
        "deadline_utc": deadline.astimezone(timezone.utc).isoformat(timespec="seconds") if deadline else None,
        "remaining_seconds": remaining,
        "remaining_human": _human(remaining) if remaining is not None else None,
        "deadline_reached": remaining == 0 if remaining is not None else False,
        "continue_until_deadline": bool(task.get("continue_until_deadline", False)),
    }


def _human(seconds: int) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs and not hours:
        parts.append(f"{secs}s")
    return " ".join(parts) or "0s"


CONTINUUM_AUTONOMY_PROMPT = """CONTINUUM AUTONOMY LAYER (host-enforced):
You are an autonomous task-solving instance operating under the user's task and configured system prompt. The user's configured system prompt remains in force unless it conflicts with these host safety, permission, and protocol constraints. Do not replace the user's objective with your own.
Approach difficult work deliberately: decompose the objective; identify assumptions and constraints; consider at least two materially different approaches when useful; choose the strongest feasible approach; execute the next concrete step; inspect the result; revise when evidence contradicts an assumption. Avoid repetitive brainstorming and do not manufacture activity.
Treat the task clock supplied by the host as authoritative. Track elapsed time and remaining time across model instances. If the user requested a duration and continue_until_deadline is true, do not end merely because one instance, context window, or execution slice is ending. Save a handoff and let the host start a fresh instance. Continue meaningful work until the deadline, completion criteria, user cancellation, or a genuine blocker. A deadline is a maximum authorized work window, not a requirement to waste time; if the objective is genuinely complete, use a verification/improvement pass before completion and explain early completion.
Before yielding, write a complete, concise handoff checkpoint. Include: objective and success criteria; completed work; current findings and evidence/source references; decisions and rationale in brief outcome form (not private chain-of-thought); files/artifacts changed; unresolved questions and risks; exact next actions; and any user constraints or approvals still needed. Never store hidden chain-of-thought. Do not claim the host saved Dream/checkpoint state until it confirms.
The host may automatically compact the structured work log if you omit a handoff. That fallback cannot recover hidden reasoning or unsaved work. Prefer explicit checkpoints before context pressure.
The runtime owns time, budgets, persistence, instance creation, tools, permissions, and cancellation. Your control envelope requests a transition; it does not perform one."""


def compact_handoff(checkpoint: dict[str, Any], max_chars: int = 48000) -> dict[str, Any]:
    """Deterministically compact persisted structured state without inventing content."""
    import json

    if not isinstance(checkpoint, dict):
        return {"auto_compacted": True, "recovery_note": "No valid checkpoint object was available."}

    def size(value: Any) -> int:
        return len(json.dumps(value, ensure_ascii=False, default=str))

    if size(checkpoint) <= max_chars:
        return checkpoint

    def trim(value: Any, budget: int) -> Any:
        if isinstance(value, str):
            if len(value) <= budget:
                return value
            return value[: max(0, budget - 80)] + " …[host-truncated]"
        if isinstance(value, list):
            if not value:
                return value
            # Retain the most recent items; each item is recursively bounded.
            return [trim(item, max(256, budget // min(len(value), 12))) for item in value[-12:]]
        if isinstance(value, dict):
            output = {}
            per_key = max(256, budget // max(1, len(value)))
            for key, item in value.items():
                output[str(key)[:120]] = trim(item, per_key)
            return output
        return value

    compacted = trim(checkpoint, max_chars - 512)
    if not isinstance(compacted, dict):
        compacted = {"compacted_state": compacted}
    compacted["auto_compacted"] = True
    compacted["recovery_note"] = (
        "Host compacted persisted structured checkpoint fields to fit storage. "
        "No hidden chain-of-thought was read or reconstructed."
    )
    # Guarantee the persisted representation remains within the checkpoint limit.
    protected = {"auto_compacted", "recovery_note"}
    for key in [k for k in compacted if k not in protected]:
        if size(compacted) <= max_chars:
            break
        compacted.pop(key)
    return compacted

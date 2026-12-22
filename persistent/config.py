from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

class SettingsUnavailable(RuntimeError):
    """The settings file exists but cannot be loaded. Callers must not guess replacement values."""


DEFAULT_MODEL = ""
DEFAULT_PROVIDER = "ollama-local"
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,239}$")
PROVIDER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$")
ALLOWED_SETTINGS = {
    "model", "provider_id", "timezone", "memory_enabled",
    "notifications_enabled", "max_tool_rounds", "request_timeout", "user_system_prompt",
}


def detect_timezone() -> str:
    """Find an IANA timezone without adding a runtime dependency."""
    candidate = os.environ.get("TZ", "").strip()
    candidates = [candidate] if candidate else []
    localtime = os.path.realpath("/etc/localtime")
    marker = "/zoneinfo/"
    if marker in localtime:
        candidates.append(localtime.split(marker, 1)[1])
    timezone_file = Path("/etc/timezone")
    if timezone_file.exists():
        candidates.append(timezone_file.read_text(encoding="utf-8").strip())
    local_tz = datetime.now().astimezone().tzinfo
    key = getattr(local_tz, "key", None)
    if key:
        candidates.append(key)
    for name in candidates:
        try:
            ZoneInfo(name)
            return name
        except (ZoneInfoNotFoundError, ValueError):
            continue
    return "UTC"


def default_home() -> Path:
    configured = os.environ.get("PERSISTENT_HOME")
    return Path(configured).expanduser() if configured else Path.home() / ".persistent"


@dataclass(frozen=True)
class PersistentSettings:
    # Empty model means "use the selected provider's default_model".
    model: str = DEFAULT_MODEL
    provider_id: str = DEFAULT_PROVIDER
    timezone: str = "UTC"
    memory_enabled: bool = True
    notifications_enabled: bool = True
    max_tool_rounds: int = 4
    request_timeout: int = 180
    user_system_prompt: str = ""

    @classmethod
    def defaults(cls) -> "PersistentSettings":
        return cls(timezone=detect_timezone())

    @classmethod
    def load(cls, path: Path) -> "PersistentSettings":
        defaults = asdict(cls.defaults())
        if path.exists():
            try:
                incoming = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Could not read Recursive/Continuum settings: {exc}") from exc
            if not isinstance(incoming, dict):
                raise ValueError("Settings must be a JSON object.")
            defaults.update({k: v for k, v in incoming.items() if k in ALLOWED_SETTINGS})
        return cls.from_mapping(defaults)

    @classmethod
    def from_mapping(cls, values: dict) -> "PersistentSettings":
        unknown = set(values) - ALLOWED_SETTINGS
        if unknown:
            raise ValueError("Unknown settings: " + ", ".join(sorted(unknown)))
        model = values.get("model", DEFAULT_MODEL)
        if not isinstance(model, str) or (model and not MODEL_RE.fullmatch(model)):
            raise ValueError("Invalid model identifier.")
        provider_id = values.get("provider_id", DEFAULT_PROVIDER)
        if not isinstance(provider_id, str) or not PROVIDER_RE.fullmatch(provider_id):
            raise ValueError("Invalid provider id.")
        timezone = values.get("timezone", detect_timezone())
        if not isinstance(timezone, str) or len(timezone) > 80:
            raise ValueError("Timezone must be an IANA timezone name.")
        try:
            ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            # ValueError covers malformed names (absolute paths, embedded NULs);
            # both must surface as a settings error, not an unhandled 500.
            raise ValueError(f"Unknown IANA timezone: {timezone}") from exc
        for key in ("memory_enabled", "notifications_enabled"):
            if not isinstance(values.get(key, True), bool):
                raise ValueError(f"{key} must be true or false.")
        rounds = values.get("max_tool_rounds", 4)
        timeout = values.get("request_timeout", 180)
        user_system_prompt = values.get("user_system_prompt", "")
        if not isinstance(user_system_prompt, str) or len(user_system_prompt) > 12000:
            raise ValueError("user_system_prompt must be a string of at most 12000 characters.")
        if type(rounds) is not int or not 1 <= rounds <= 8:
            raise ValueError("max_tool_rounds must be between 1 and 8.")
        if type(timeout) is not int or not 10 <= timeout <= 600:
            raise ValueError("request_timeout must be between 10 and 600 seconds.")
        return cls(
            model=model,
            provider_id=provider_id,
            timezone=timezone,
            memory_enabled=values.get("memory_enabled", True),
            notifications_enabled=values.get("notifications_enabled", True),
            max_tool_rounds=rounds,
            request_timeout=timeout,
            user_system_prompt=user_system_prompt,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        temporary.replace(path)
        try:
            os.chmod(path.parent, 0o700)
        except OSError:
            pass

    def update(self, changes: dict) -> "PersistentSettings":
        if not isinstance(changes, dict):
            raise ValueError("Settings updates must be a JSON object.")
        return self.from_mapping({**asdict(self), **changes})

"""First-run setup for Forge: detect the system, runtimes, and local account hints, then persist a profile.

The profile lives at forge-data/profile.json (git-ignored). It never contains API keys or tokens;
it only records whether a token was found. Secrets stay per-request, as in engines.py.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PROFILE_PATH = ROOT / "forge-data" / "profile.json"
PROFILE_VERSION = 1
RUNTIMES = ("mlx", "transformers", "ollama", "openai_compatible")
OLLAMA_URL = "http://127.0.0.1:11434"
LLAMACPP_URL = "http://127.0.0.1:8080"
LMSTUDIO_URL = "http://127.0.0.1:1234"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _has_module(name: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _run(cmd: list[str], timeout: float = 5) -> str:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return done.stdout.strip() if done.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _probe(url: str, timeout: float = 0.8) -> dict[str, Any] | None:
    try:
        with _OPENER.open(url, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def detect_system() -> dict[str, Any]:
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    info: dict[str, Any] = {
        "os": platform.system(),
        "os_version": platform.mac_ver()[0] if platform.system() == "Darwin" else platform.release(),
        "machine": platform.machine(),
        "apple_silicon": apple,
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 0,
        "chip": _run(["sysctl", "-n", "machdep.cpu.brand_string"]) if platform.system() == "Darwin" else platform.processor(),
        "ram_gb": None,
        "disk_free_gb": round(shutil.disk_usage(ROOT).free / 1024 ** 3, 1),
        "gpus": [],
    }
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        for line in _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).splitlines():
            name, _, mem = line.partition(",")
            if name.strip():
                info["gpus"].append({"name": name.strip(), "memory": mem.strip()})
    return info


def detect_runtimes(system: dict[str, Any]) -> list[dict[str, Any]]:
    """Return every known runtime with availability, a score, and the Forge engine id it maps to."""
    with ThreadPoolExecutor(max_workers=3) as pool:
        ollama = pool.submit(_probe, OLLAMA_URL + "/api/tags")
        llama = pool.submit(_probe, LLAMACPP_URL + "/v1/models")
        lmstudio = pool.submit(_probe, LMSTUDIO_URL + "/v1/models")
        ollama_data, llama_data, lms_data = ollama.result(), llama.result(), lmstudio.result()

    def ids(data: dict[str, Any] | None, key: str, field: str) -> list[str]:
        return sorted(str(m[field]) for m in (data or {}).get(key, []) if isinstance(m, dict) and field in m)

    cuda = bool(system.get("gpus"))
    mlx_ready = system["apple_silicon"] and _has_module("mlx_lm")
    torch_ready = _has_module("torch") and _has_module("transformers")
    device = "CUDA" if cuda else "Apple MPS" if system["apple_silicon"] else "CPU"
    out = [
        {"id": "mlx", "runtime": "mlx", "label": "MLX (Apple silicon)", "available": bool(mlx_ready), "score": 100, "endpoint": None, "models": [],
         "detail": "MLX-LM is installed." if mlx_ready else ("Apple silicon detected; MLX-LM is not installed yet." if system["apple_silicon"] else "Requires Apple silicon macOS.")},
        {"id": "transformers", "runtime": "transformers", "label": "Transformers (" + device + ")", "available": bool(torch_ready), "score": 90 if cuda else 50 if system["apple_silicon"] else 20, "endpoint": None, "models": [],
         "detail": "PyTorch and Transformers are installed." if torch_ready else "Install torch and transformers to enable."},
        {"id": "ollama", "runtime": "ollama", "label": "Ollama", "available": ollama_data is not None, "score": 70, "endpoint": OLLAMA_URL, "models": ids(ollama_data, "models", "name"),
         "detail": "Server running at " + OLLAMA_URL + "." if ollama_data is not None else ("Ollama is installed but not running. Start it with: ollama serve" if shutil.which("ollama") else "Ollama was not found.")},
        {"id": "llamacpp", "runtime": "openai_compatible", "label": "llama.cpp server", "available": llama_data is not None, "score": 65, "endpoint": LLAMACPP_URL, "models": ids(llama_data, "data", "id"),
         "detail": "llama-server answering at " + LLAMACPP_URL + "." if llama_data is not None else ("llama.cpp is installed but no server is running. Start one with: llama-server -m <model.gguf>" if (shutil.which("llama-server") or shutil.which("llama-cli")) else "No llama.cpp server found on port 8080.")},
        {"id": "lmstudio", "runtime": "openai_compatible", "label": "LM Studio server", "available": lms_data is not None, "score": 60, "endpoint": LMSTUDIO_URL, "models": ids(lms_data, "data", "id"),
         "detail": "Server running at " + LMSTUDIO_URL + "." if lms_data is not None else "No LM Studio server found on port 1234."},
        {"id": "cloud_endpoint", "runtime": "openai_compatible", "label": "OpenAI-compatible endpoint", "available": True, "score": 10, "endpoint": None, "models": [],
         "requires_configuration": True, "detail": "Use a remote API or server such as OpenAI, vLLM, or a hosted inference endpoint. API keys are configured separately in Run settings."},
    ]
    return out


def recommend(runtimes: list[dict[str, Any]]) -> dict[str, Any] | None:
    # An endpoint that still needs a URL/key is a valid manual choice, not an auto-detected runtime.
    ready = [r for r in runtimes if r["available"] and not r.get("requires_configuration")]
    return max(ready, key=lambda r: r["score"]) if ready else None


def detect_accounts() -> dict[str, Any]:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    git_name = _run(["git", "config", "--get", "user.name"]) if shutil.which("git") else ""
    git_email = _run(["git", "config", "--get", "user.email"]) if shutil.which("git") else ""
    return {
        "os_user": os.environ.get("USER") or os.environ.get("USERNAME") or "",
        "git_name": git_name,
        "git_email": git_email,
        "huggingface_token_found": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or (hf_home / "token").is_file()),
        "openai_key_found": bool(os.environ.get("OPENAI_API_KEY")),
        "ssh_key_found": any((Path.home() / ".ssh" / name).is_file() for name in ("id_ed25519", "id_rsa", "id_ecdsa")),
    }


def detect_all() -> dict[str, Any]:
    system = detect_system()
    runtimes = detect_runtimes(system)
    best = recommend(runtimes)
    return {"system": system, "runtimes": runtimes, "recommended": best["id"] if best else None, "accounts": detect_accounts(), "detected_at": time.strftime("%Y-%m-%d %H:%M:%S")}


# ---- Persistence -----------------------------------------------------------

def load_profile(path: Path | None = None) -> dict[str, Any] | None:
    path = path or PROFILE_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) and data.get("completed") else None


def clean_profile(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate user input and keep only known, bounded fields. Raises ValueError on bad input."""
    def text(key: str, limit: int) -> str:
        value = str(raw.get(key) or "").strip()
        if len(value) > limit or any(ord(c) < 32 for c in value):
            raise ValueError(key.replace("_", " ").capitalize() + " is too long or has control characters.")
        return value

    runtime = text("runtime", 40)
    if runtime not in RUNTIMES:
        raise ValueError("Runtime must be one of: " + ", ".join(RUNTIMES) + ".")
    endpoint = text("endpoint", 500)
    if endpoint:
        from engines import validate_endpoint
        endpoint = validate_endpoint(endpoint)
    elif runtime == "openai_compatible":
        raise ValueError("The OpenAI-compatible runtime needs an endpoint URL.")
    runtime_choice = text("runtime_choice", 40) or runtime
    choice_runtime = {
        "mlx": "mlx",
        "transformers": "transformers",
        "ollama": "ollama",
        "llamacpp": "openai_compatible",
        "lmstudio": "openai_compatible",
        "cloud_endpoint": "openai_compatible",
        "openai_compatible": "openai_compatible",  # Legacy API clients may omit a specific endpoint choice.
    }
    if runtime_choice not in choice_runtime:
        raise ValueError("Choose a supported runtime option.")
    if choice_runtime[runtime_choice] != runtime:
        raise ValueError("The selected runtime option does not match the runtime configuration.")
    email = text("email", 200)
    if email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise ValueError("Email address looks invalid.")
    ssh_host = text("ssh_host", 255)
    if ssh_host and not re.fullmatch(r"[A-Za-z0-9_.@][A-Za-z0-9_.@-]{0,254}", ssh_host):
        raise ValueError("SSH host looks invalid.")
    return {
        "display_name": text("display_name", 80), "email": email, "hf_username": text("hf_username", 80),
        "runtime": runtime, "runtime_choice": runtime_choice, "endpoint": endpoint or None,
        "model": text("model", 240), "ssh_host": ssh_host,
    }


def save_profile(raw: dict[str, Any], detected: dict[str, Any] | None = None, path: Path | None = None) -> dict[str, Any]:
    path = path or PROFILE_PATH
    profile = clean_profile(raw)
    previous = None
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    profile.update(
        version=PROFILE_VERSION, completed=True,
        completed_at=(previous or {}).get("completed_at", now), updated_at=now,
        system=(detected or {}).get("system"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    # Create the file owner-only from the start, so it is never briefly readable by others.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(profile, indent=2))
    os.replace(tmp, path)
    return profile


def reset_profile(path: Path | None = None) -> None:
    (path or PROFILE_PATH).unlink(missing_ok=True)

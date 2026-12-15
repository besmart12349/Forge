"""Install an inference engine from the first-run menu.

Commands come from a short whitelist and run as argument lists (never through a shell).
Auto mode picks MLX-LM on Apple silicon and Ollama everywhere else.
"""
from __future__ import annotations

import importlib
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Callable

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import setup_profile as sp

router = APIRouter()
ENGINES = ("auto", "mlx", "ollama", "llamacpp")
MLX_SPEC = "mlx-lm[train]>=0.25,<1"
EXTRA_BIN = ("/opt/homebrew/bin", "/usr/local/bin", "/home/linuxbrew/.linuxbrew/bin")
LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}
COMMAND_TIMEOUT_SECONDS = 30 * 60
JOB_HISTORY = 20
JOB_LOG_LINES = 200
JOB_LINE_CHARS = 400


def _find(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for folder in EXTRA_BIN:
        candidate = os.path.join(folder, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def plan_install(system: dict[str, Any], engine: str = "auto", find: Callable[[str], str | None] = _find) -> dict[str, Any]:
    """Describe how to install an engine on this machine. Raises ValueError for unknown or unsupported engines."""
    if engine not in ENGINES:
        raise ValueError("Engine must be one of: " + ", ".join(ENGINES) + ".")
    os_name = system["os"]
    if engine == "auto":
        engine = "mlx" if system["apple_silicon"] else "ollama"
    plan: dict[str, Any] = {"engine": engine, "command": None, "start_server": False, "installed": False, "manual": "", "note": ""}
    brew, winget = find("brew"), find("winget")
    if engine == "mlx":
        if not system["apple_silicon"]:
            raise ValueError("MLX needs Apple silicon macOS.")
        plan.update(label="MLX-LM", command=[sys.executable, "-m", "pip", "install", MLX_SPEC], manual='pip install "mlx-lm[train]"',
                    note="Installs into Forge's own Python environment.")
        plan["auto"] = True
    elif engine == "ollama":
        installed = bool(find("ollama"))
        if os_name in ("Darwin", "Linux") and brew:
            command = [brew, "install", "ollama"]
        elif os_name == "Windows" and winget:
            command = [winget, "install", "-e", "--id", "Ollama.Ollama", "--silent", "--accept-package-agreements", "--accept-source-agreements"]
        else:
            command = None
        manual = "curl -fsSL https://ollama.com/install.sh | sh" if os_name == "Linux" else "Download the installer from https://ollama.com/download"
        plan.update(label="Ollama", command=command, manual=manual, start_server=True, installed=installed,
                    note="Ollama is already installed; Forge will start its server." if installed else "Forge will start the Ollama server after installing.")
        plan["auto"] = installed or command is not None
    else:
        installed = bool(find("llama-server"))
        if os_name in ("Darwin", "Linux") and brew:
            command = [brew, "install", "llama.cpp"]
        elif os_name == "Windows" and winget:
            command = [winget, "install", "-e", "--id", "ggml.llamacpp", "--silent", "--accept-package-agreements", "--accept-source-agreements"]
        else:
            command = None
        plan.update(label="llama.cpp", command=command, manual="See https://github.com/ggml-org/llama.cpp#quick-start", installed=installed,
                    note="This installs the server only. Start it with a GGUF model: llama-server -m <model.gguf> --port 8080.")
        plan["auto"] = command is not None and not installed
    if plan["installed"] and plan["engine"] == "ollama":
        plan["command_text"] = "ollama serve"
    else:
        plan["command_text"] = shlex.join(plan["command"]) if plan["command"] else ""
    return plan


def public_plan(plan: dict[str, Any]) -> dict[str, Any]:
    return {k: plan[k] for k in ("engine", "label", "auto", "installed", "command_text", "manual", "note")}


def _start_ollama(log: Callable[[str], None]) -> None:
    url = sp.OLLAMA_URL + "/api/tags"
    if sp._probe(url):
        log("Ollama server is already running.")
        return
    exe = _find("ollama")
    if exe:
        log("Starting the Ollama server...")
        subprocess.Popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=(os.name != "nt"))
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if sp._probe(url):
            log("Ollama is running.")
            return
        time.sleep(1)
    raise RuntimeError("Ollama is installed, but its server did not answer on " + sp.OLLAMA_URL + ".")


def _refresh_dependency_checks() -> None:
    importlib.invalidate_caches()
    dependency_module = sys.modules.get("deps")
    if dependency_module is not None:
        dependency_module.clear_cache()


def _work(job: dict[str, Any], plan: dict[str, Any]) -> None:
    def log(text: str) -> None:
        with LOCK:
            job["logs"] = (job["logs"] + [text[-JOB_LINE_CHARS:]])[-JOB_LOG_LINES:]

    try:
        if not plan["installed"]:
            command = plan["command"]
            log("$ " + shlex.join(command))
            env = {**os.environ, "HOMEBREW_NO_AUTO_UPDATE": "1", "NONINTERACTIVE": "1"}
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env)
            timed_out = threading.Event()

            def stop_timed_out_process() -> None:
                if proc.poll() is None:
                    timed_out.set()
                    try:
                        proc.kill()
                    except OSError:
                        pass

            watchdog = threading.Timer(COMMAND_TIMEOUT_SECONDS, stop_timed_out_process)
            watchdog.start()
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    if line.strip():
                        log(line.rstrip())
                code = proc.wait()
            finally:
                watchdog.cancel()
            if timed_out.is_set():
                raise RuntimeError("The installer timed out after 30 minutes.")
            if code:
                raise RuntimeError("The installer exited with code " + str(code) + ".")
        _refresh_dependency_checks()
        if plan["start_server"]:
            _start_ollama(log)
        status, error = "done", None
    except Exception as exc:
        status, error = "failed", str(exc)
        log("Error: " + str(exc))
    with LOCK:
        job.update(status=status, error=error, ended_at=time.strftime("%Y-%m-%d %H:%M:%S"))


class InstallRequest(BaseModel):
    engine: str = Field(default="auto", max_length=20)
    approved: bool = Field(strict=True)


@router.get("/api/setup/install-plan")
def get_plan(engine: str = "auto") -> dict[str, Any]:
    try:
        return public_plan(plan_install(sp.detect_system(), engine))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/api/setup/install")
def start_install(body: InstallRequest) -> dict[str, str]:
    if body.approved is not True:
        raise HTTPException(400, "Install needs your approval.")
    try:
        plan = plan_install(sp.detect_system(), body.engine)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not plan["auto"]:
        raise HTTPException(400, "Automatic install is not available here. Run manually: " + (plan["manual"] or plan["note"]))
    with LOCK:
        if any(j["status"] == "running" for j in JOBS.values()):
            raise HTTPException(409, "An install is already running.")
        job_id = uuid.uuid4().hex[:12]
        job = {"id": job_id, "engine": plan["engine"], "status": "running", "logs": [], "error": None, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        JOBS[job_id] = job
        finished = [key for key, item in JOBS.items() if item["status"] != "running"]
        for old_id in finished[:-JOB_HISTORY]:
            JOBS.pop(old_id, None)
    threading.Thread(target=_work, args=(job, plan), name="forge-install-" + job_id, daemon=True).start()
    return {"id": job_id}


@router.get("/api/setup/install/{job_id}")
def get_install(job_id: str) -> dict[str, Any]:
    with LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown install job.")
        return dict(job)

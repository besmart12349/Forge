"""Missing-dependency checks and approved installs for Forge features.

A feature (for example SWE-bench, which needs Docker plus its Python packages) lists what it needs. Forge reports what is
missing, the user approves, and the installer then runs only whitelisted argument lists: never a shell, never sudo, never
an install script. Anything Forge cannot do safely on this machine comes back as manual steps.

Every machine interaction goes through an Env object, so tests can drive the whole flow with fakes.
"""
from __future__ import annotations

import copy
import importlib
import importlib.util
import os
import platform
import re
import shlex
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, Body, HTTPException

import setup_install as si

router = APIRouter()

CHECK_TTL_SECONDS = 10.0
DOCKER_WAIT_SECONDS = 15 * 60
DOCKER_POLL_SECONDS = 3.0
DOCKER_REPORT_SECONDS = 30.0
COMMAND_TIMEOUT_SECONDS = 30 * 60
PROBE_TIMEOUT_SECONDS = 5.0
MAX_IDS = 12
JOB_LOG_LINES = 200
JOB_LINE_CHARS = 400
JOB_HISTORY = 20
ACTIVE_STATES = ("queued", "running", "waiting_for_docker")

OPEN_DOCKER = ("/usr/bin/open", "-a", "Docker")
BREW_DOCKER = ("install", "--cask", "docker")
WINGET_DOCKER = ("install", "-e", "--id", "Docker.DockerDesktop", "--accept-package-agreements", "--accept-source-agreements")
DOCKER_INFO = ("info", "--format", "{{.ServerVersion}}")
DOCKER_APP_BIN = "/Applications/Docker.app/Contents/Resources/bin/docker"

MAC_DOCKER_URL = "https://docs.docker.com/desktop/setup/install/mac-install/"
WIN_DOCKER_URL = "https://docs.docker.com/desktop/setup/install/windows-install/"
LINUX_DOCKER_URL = "https://docs.docker.com/engine/install/"

LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}
_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()
_clock: Callable[[], float] = time.monotonic


class DepError(RuntimeError):
    """A step failed in a way the user should see."""


class DepsBusy(RuntimeError):
    """Another dependency install is already running."""


@dataclass
class Env:
    """Everything the module touches on the machine. Tests replace each field with a fake."""

    system: dict[str, Any]
    python: str
    find: Callable[[str], str | None]
    has_module: Callable[[str], bool]
    probe: Callable[[list[str], float], int]
    execute: Callable[[list[str], Callable[[str], None]], int]
    refresh: Callable[[], None] = lambda: None
    now: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep

    @property
    def os_name(self) -> str:
        return str(self.system.get("os") or "")

    @property
    def apple_silicon(self) -> bool:
        return bool(self.system.get("apple_silicon"))


@dataclass
class Plan:
    """How Forge would install one dependency on this machine."""

    auto: bool = False
    steps: list[str] = field(default_factory=list)
    commands: list[list[str]] = field(default_factory=list)
    manual: str = ""
    url: str = ""
    wait_docker: bool = False
    admin_prompt: bool = False
    reboot: bool = False
    note: str = ""


@dataclass(frozen=True)
class Dependency:
    id: str
    label: str
    kind: str  # "python", "system" or "app"
    check: Callable[[Env], bool]
    plan: Callable[[Env], Plan]
    pip_spec: str = ""
    modules: tuple[str, ...] = ()


# ---- Real machine -----------------------------------------------------------

def _find_tool(name: str, python: str) -> str | None:
    folder = Path(python).parent
    candidates = [folder / name, folder / (name + ".exe")]
    if name == "docker":
        candidates.append(Path(DOCKER_APP_BIN))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return si._find(name)


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _probe_exit(argv: list[str], timeout: float) -> int:
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout).returncode
    except (OSError, subprocess.SubprocessError):
        return 127


def _execute(argv: list[str], log: Callable[[str], None]) -> int:
    env = {**os.environ, "HOMEBREW_NO_AUTO_UPDATE": "1", "NONINTERACTIVE": "1"}
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env)
    watchdog = threading.Timer(COMMAND_TIMEOUT_SECONDS, proc.kill)
    watchdog.start()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.strip():
                log(line.rstrip())
        return proc.wait()
    finally:
        watchdog.cancel()


def make_env() -> Env:
    name = platform.system()
    python = sys.executable
    return Env(
        system={"os": name, "apple_silicon": name == "Darwin" and platform.machine() == "arm64"},
        python=python,
        find=lambda tool: _find_tool(tool, python),
        has_module=_has_module,
        probe=_probe_exit,
        execute=_execute,
        refresh=importlib.invalidate_caches,
    )


# ---- Python packages --------------------------------------------------------

def _pip_dependency(dep_id: str, label: str, spec: str, modules: tuple[str, ...], url: str, *,
                    apple_only: bool = False, extra: Callable[[Env], bool] | None = None, note: str = "") -> Dependency:
    def check(env: Env) -> bool:
        return all(env.has_module(name) for name in modules) and (extra is None or extra(env))

    def plan(env: Env) -> Plan:
        manual = 'python -m pip install "' + spec + '"'
        if apple_only and not env.apple_silicon:
            return Plan(auto=False, steps=["Use an Apple silicon Mac for " + label + "."],
                        manual=label + " runs only on Apple silicon Macs. Forge cannot install it on this machine.", url=url)
        return Plan(auto=True, commands=[[env.python, "-m", "pip", "install", spec]],
                    steps=["Install " + spec + " with pip into Forge's Python environment."],
                    manual=manual, url=url, note=note)

    return Dependency(dep_id, label, "python", check, plan, pip_spec=spec, modules=modules)


# ---- Docker -----------------------------------------------------------------

def _docker_check(env: Env) -> bool:
    return env.find("docker") is not None


def _docker_plan(env: Env) -> Plan:
    if env.os_name == "Darwin":
        brew = env.find("brew")
        manual = "Download Docker Desktop for Mac from " + MAC_DOCKER_URL + " and move it to Applications."
        if brew:
            return Plan(auto=True, commands=[[brew, *BREW_DOCKER]],
                        steps=["Install Docker Desktop with Homebrew (brew install --cask docker)."],
                        manual=manual, url=MAC_DOCKER_URL,
                        note="Homebrew may ask for your Mac password. Forge runs without a terminal, so if the install stops, use the link instead.")
        return Plan(auto=False, steps=["Install Docker Desktop for Mac."], manual=manual, url=MAC_DOCKER_URL,
                    note="Homebrew is not installed, so Forge cannot install Docker Desktop for you.")
    if env.os_name == "Windows":
        manual = ("Download Docker Desktop for Windows from " + WIN_DOCKER_URL + " and run the installer. "
                  "Windows may ask for an administrator password, and a restart may be needed.")
        winget = env.find("winget")
        if winget:
            return Plan(auto=True, commands=[[winget, *WINGET_DOCKER]],
                        steps=["Install Docker Desktop with winget (winget install -e --id Docker.DockerDesktop)."],
                        manual=manual, url=WIN_DOCKER_URL, admin_prompt=True, reboot=True,
                        note="Windows may show an administrator prompt. Forge never raises its own privileges, so approve the prompt yourself if it appears.")
        return Plan(auto=False, steps=["Install Docker Desktop for Windows."], manual=manual, url=WIN_DOCKER_URL,
                    note="winget is not available, so Forge cannot install Docker Desktop for you.")
    return Plan(auto=False, steps=["Install Docker Engine for your Linux distribution.", "Make sure the Docker service is running, then check again."],
                manual=("Forge does not install Docker on Linux. Follow " + LINUX_DOCKER_URL + " for your distribution, "
                        "then start the Docker service and check again. Forge never runs install scripts or sudo for you."),
                url=LINUX_DOCKER_URL)


def _daemon_check(env: Env) -> bool:
    docker = env.find("docker")
    return docker is not None and env.probe([docker, *DOCKER_INFO], PROBE_TIMEOUT_SECONDS) == 0


def _daemon_plan(env: Env) -> Plan:
    if env.os_name == "Darwin":
        manual = "Open Docker Desktop from Applications and wait until it says Docker Desktop is running. Then check again."
        if env.find("docker") or env.find("brew"):
            return Plan(auto=True, commands=[list(OPEN_DOCKER)],
                        steps=["Start Docker Desktop (open -a Docker).", "Wait up to 15 minutes for the Docker engine to answer."],
                        manual=manual, url=MAC_DOCKER_URL, wait_docker=True)
        return Plan(auto=False, steps=["Install Docker Desktop first.", "Then start it."],
                    manual="Install Docker Desktop from " + MAC_DOCKER_URL + ", start it, then check again.", url=MAC_DOCKER_URL)
    if env.os_name == "Windows":
        return Plan(auto=False, steps=["Start Docker Desktop from the Start menu.", "Wait until it reports that Docker Desktop is running."],
                    manual="Start Docker Desktop, wait until it reports that it is running, then check again. Forge does not start Windows services for you.",
                    url=WIN_DOCKER_URL)
    return Plan(auto=False, steps=["Start the Docker service."],
                manual=("Start the Docker Engine service with your system's service manager (for example systemctl start docker on systemd), "
                        "then check again. Forge does not run these commands for you."),
                url=LINUX_DOCKER_URL)


# ---- Registry and features --------------------------------------------------

REGISTRY: dict[str, Dependency] = {dep.id: dep for dep in [
    _pip_dependency("mlx_lm", "MLX-LM (local training and chat)", "mlx-lm[train]>=0.25,<1", ("mlx_lm",),
                    "https://pypi.org/project/mlx-lm/", apple_only=True),
    _pip_dependency("mlx_vlm", "MLX-VLM (vision models and training)", "mlx-vlm[train]", ("mlx_vlm", "mlx_vlm.train"),
                    "https://pypi.org/project/mlx-vlm/", apple_only=True),
    _pip_dependency("torch", "PyTorch", "torch", ("torch",), "https://pytorch.org/get-started/locally/",
                    note="A large download. On Linux, pip may fetch the CUDA build, which is several GB."),
    _pip_dependency("transformers", "Transformers", "transformers", ("transformers",), "https://pypi.org/project/transformers/"),
    _pip_dependency("datasets", "Datasets", "datasets>=3,<5", ("datasets",), "https://pypi.org/project/datasets/"),
    _pip_dependency("peft", "PEFT (LoRA adapters)", "peft", ("peft",), "https://pypi.org/project/peft/"),
    _pip_dependency("minisweagent", "mini-swe-agent (SWE-bench agent)", "mini-swe-agent>=2,<3", ("minisweagent",),
                    "https://pypi.org/project/mini-swe-agent/", extra=lambda env: env.find("mini-extra") is not None,
                    note="This also provides the mini-extra command that SWE-bench runs use."),
    _pip_dependency("swebench", "SWE-bench grading", "swebench>=2,<5", ("swebench",), "https://pypi.org/project/swebench/"),
    _pip_dependency("pillow", "Pillow (image support)", "Pillow", ("PIL",), "https://pypi.org/project/pillow/"),
    Dependency("docker", "Docker (command line and Docker Desktop)", "system", _docker_check, _docker_plan),
    Dependency("docker_daemon", "Docker engine running", "app", _daemon_check, _daemon_plan),
]}

FEATURES: dict[str, tuple[str, tuple[str, ...]]] = {
    "swebench": ("SWE-bench runs", ("docker", "docker_daemon", "minisweagent", "swebench")),
    "humaneval": ("HumanEval local runner", ("datasets",)),
    "benchmark_datasets": ("Public benchmark datasets", ("datasets",)),
    "mlx_training": ("MLX training", ("mlx_lm",)),
    "mlx_inference": ("MLX local inference", ("mlx_lm",)),
    "mlx_vision": ("MLX vision", ("mlx_vlm",)),
    "transformers": ("Transformers inference", ("torch", "transformers")),
    "transformers_adapter": ("Transformers adapter inference", ("torch", "transformers", "peft")),
    "transformers_vision": ("Transformers image inference", ("torch", "transformers", "pillow")),
    "transformers_vision_adapter": ("Transformers image and adapter inference", ("torch", "transformers", "pillow", "peft")),
    "transformers_training": ("Transformers training", ("torch", "transformers", "datasets", "peft")),
}

PIP_SPECS = frozenset(dep.pip_spec for dep in REGISTRY.values() if dep.pip_spec)


# ---- Checks -----------------------------------------------------------------

def _describe(dep: Dependency, env: Env) -> dict[str, Any]:
    plan = dep.plan(env)
    return {
        "id": dep.id, "label": dep.label, "kind": dep.kind, "auto": plan.auto, "approval": True,
        "steps": list(plan.steps), "manual": plan.manual, "url": plan.url,
        "admin_prompt": plan.admin_prompt, "reboot": plan.reboot, "note": plan.note,
    }


def _evaluate(feature: str, env: Env) -> dict[str, Any]:
    missing = [_describe(REGISTRY[dep_id], env) for dep_id in FEATURES[feature][1] if not REGISTRY[dep_id].check(env)]
    return {"feature": feature, "ready": not missing, "missing": missing}


def _cached(feature: str) -> dict[str, Any] | None:
    with _CACHE_LOCK:
        item = _CACHE.get(feature)
        if item and _clock() - item[0] < CHECK_TTL_SECONDS:
            return copy.deepcopy(item[1])
    return None


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def check(feature: str, env: Env | None = None) -> dict[str, Any]:
    """Report what a feature still needs. Results are cached for a few seconds when using the real machine."""
    if feature not in FEATURES:
        raise ValueError("Unknown feature. Use one of: " + ", ".join(FEATURES) + ".")
    if env is not None:
        return _evaluate(feature, env)
    cached = _cached(feature)
    if cached is not None:
        return cached
    result = _evaluate(feature, make_env())
    with _CACHE_LOCK:
        _CACHE[feature] = (_clock(), copy.deepcopy(result))
    return result


# ---- Install jobs -----------------------------------------------------------

def _clean(text: str) -> str:
    text = "".join(ch if ch == "\t" or ord(ch) >= 32 else " " for ch in str(text))
    text = re.sub(r"(?i)(\b[a-z][a-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@", r"\1***@", text)
    text = re.sub(r"\b(?:hf_|sk-|gh[pousr]_|github_pat_)[A-Za-z0-9_\-]{6,}", "***", text)
    return text.strip()[:JOB_LINE_CHARS]


def _allowed_command(argv: list[str], env: Env) -> bool:
    """Only the exact commands Forge is designed to run. Anything else is refused before it starts."""
    if not argv or not all(isinstance(part, str) for part in argv):
        return False
    head, rest = argv[0], tuple(argv[1:])
    if head == env.python:
        return len(rest) == 4 and rest[:3] == ("-m", "pip", "install") and rest[3] in PIP_SPECS
    if os.path.isabs(head) and os.path.basename(head) == "brew":
        return rest == BREW_DOCKER
    if os.path.isabs(head) and os.path.basename(head) in ("winget", "winget.exe"):
        return rest == WINGET_DOCKER
    return tuple(argv) == OPEN_DOCKER


def _log(job_id: str, text: str) -> None:
    line = _clean(text)
    if not line:
        return
    with LOCK:
        job = JOBS[job_id]
        job["logs"] = (job["logs"] + [line])[-JOB_LOG_LINES:]


def _update(job_id: str, **fields: Any) -> None:
    with LOCK:
        JOBS[job_id].update(fields)


def _ready(ids: list[str], feature: str | None, env: Env) -> bool:
    if feature:
        return check(feature, env)["ready"]
    return all(REGISTRY[dep_id].check(env) for dep_id in ids)


def _manual_entry(dep: Dependency, plan: Plan) -> dict[str, Any]:
    return {"id": dep.id, "label": dep.label, "steps": list(plan.steps), "manual": plan.manual, "url": plan.url}


def _daemon_wait(job_id: str, env: Env) -> None:
    _update(job_id, status="waiting_for_docker", step="Waiting for Docker to start (up to 15 minutes)")
    started = env.now()
    deadline = started + DOCKER_WAIT_SECONDS
    reported = started
    while not _daemon_check(env):
        now = env.now()
        if now >= deadline:
            raise DepError("Docker did not start within 15 minutes. Start Docker Desktop yourself, then check again.")
        if now - reported >= DOCKER_REPORT_SECONDS:
            _log(job_id, "Still waiting for Docker (" + str(int(now - started)) + " s).")
            reported = now
        env.sleep(DOCKER_POLL_SECONDS)
    _log(job_id, "Docker is running.")
    _update(job_id, status="running", step="Docker is running")


def _run_job(job_id: str, env: Env) -> None:
    with LOCK:
        ids = list(JOBS[job_id]["ids"])
        feature = JOBS[job_id]["feature"]
    manual: list[dict[str, Any]] = []
    error: str | None = None

    def log(text: str) -> None:
        _log(job_id, text)

    try:
        _update(job_id, status="running", step="Checking what is missing")
        for index, dep_id in enumerate(ids, 1):
            dep = REGISTRY[dep_id]
            if dep.check(env):
                log(dep.label + " is already available.")
                continue
            plan = dep.plan(env)
            if not plan.auto:
                manual.append(_manual_entry(dep, plan))
                log(dep.label + " needs manual steps. Forge did not start anything for it.")
                continue
            _update(job_id, status="running", step="Installing " + dep.label + " (" + str(index) + " of " + str(len(ids)) + ")")
            for argv in plan.commands:
                if not _allowed_command(argv, env):
                    raise DepError("Forge refused a command that is not on its install list.")
                log("$ " + shlex.join(argv))
                code = env.execute(argv, log)
                if code:
                    raise DepError(dep.label + " installer exited with code " + str(code) + ".")
            env.refresh()
            if plan.wait_docker:
                _daemon_wait(job_id, env)
            if not dep.check(env):
                manual.append(_manual_entry(dep, plan))
                log(dep.label + " was installed, but Forge cannot see it yet. Restart Forge or your computer if needed, then check again.")
    except DepError as exc:
        error = str(exc)
    except OSError as exc:
        error = "Could not start a command: " + str(exc)
    except Exception as exc:  # Keep the job terminal even on unexpected failures.
        error = "Unexpected error: " + type(exc).__name__
    if error:
        log("Error: " + error)
    env.refresh()
    ready = _ready(ids, feature, env)
    _update(job_id, status="failed" if error else "completed", step="Stopped" if error else "Done",
            error=error, ready=ready, manual=manual, ended_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    clear_cache()


def _spawn(target: Callable[[str, Env], None], args: tuple[str, Env]) -> None:
    threading.Thread(target=target, args=args, name="forge-deps-" + args[0], daemon=True).start()


def _trim_jobs() -> None:
    finished = [job_id for job_id, job in JOBS.items() if job["status"] not in ACTIVE_STATES]
    for job_id in finished[:-JOB_HISTORY]:
        JOBS.pop(job_id, None)


def start_job(ids: list[str], feature: str | None = None, env: Env | None = None) -> str:
    """Start one background install for approved ids. Raises DepsBusy if another install is running."""
    job_id = uuid.uuid4().hex[:12]
    with LOCK:
        if any(job["status"] in ACTIVE_STATES for job in JOBS.values()):
            raise DepsBusy("A dependency install is already running.")
        JOBS[job_id] = {"job_id": job_id, "ids": list(ids), "feature": feature, "status": "queued", "step": "Waiting to start",
                        "logs": [], "manual": [], "error": None, "ready": False,
                        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "ended_at": None}
        _trim_jobs()
    _spawn(_run_job, (job_id, env if env is not None else make_env()))
    return job_id


def parse_request(body: Any) -> tuple[list[str], str | None]:
    """Validate an install request. Approval must be exactly the JSON value true."""
    if not isinstance(body, dict):
        raise ValueError("Send a JSON object with ids and approved.")
    if body.get("approved") is not True:
        raise ValueError("Install needs your approval. Send approved as true.")
    ids = body.get("ids")
    if not isinstance(ids, list) or not 1 <= len(ids) <= MAX_IDS:
        raise ValueError("Send between 1 and " + str(MAX_IDS) + " dependency ids.")
    clean: list[str] = []
    for item in ids:
        if not isinstance(item, str) or item not in REGISTRY:
            raise ValueError("Unknown dependency id.")
        if item not in clean:
            clean.append(item)
    feature = body.get("feature")
    if feature is not None and (not isinstance(feature, str) or feature not in FEATURES):
        raise ValueError("Unknown feature.")
    return clean, feature


def _public(job: dict[str, Any]) -> dict[str, Any]:
    out = dict(job)
    out["logs"] = list(job["logs"])
    out["manual"] = list(job["manual"])
    return out


# ---- HTTP -------------------------------------------------------------------

@router.get("/api/deps/check")
def get_check(feature: str = "") -> dict[str, Any]:
    try:
        return check(feature)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/api/deps/install", status_code=202)
def post_install(body: dict[str, Any] = Body(...)) -> dict[str, str]:
    try:
        ids, feature = parse_request(body)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        job_id = start_job(ids, feature)
    except DepsBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"job_id": job_id}


@router.get("/api/deps/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown dependency job.")
        return _public(job)

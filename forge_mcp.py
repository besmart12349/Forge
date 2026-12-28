"""Forge MCP server: lets Claude (desktop app or Claude Code) drive the local Forge app.

Runs as a stdio MCP server that Claude desktop launches on this Mac. Every action goes through
Forge's own HTTP API on localhost, so the same validation, job tracking and file handling apply.
server.py and forge_app.py are not modified.

Tools
  forge_status            Server health and status summary
  forge_routes            Discover every Forge API endpoint (from the live OpenAPI schema)
  forge_call              Call any /api/ endpoint. Writes need confirm=true.
  forge_list_jobs         List training, export, evaluation and other jobs
  forge_get_job           Read one job's status, progress and logs
  forge_control_job       Pause, resume or cancel a job (cancel needs confirm=true)
  forge_start_training    Start a training run (needs confirm=true)
  forge_start_export      Start an export (needs confirm=true)
  forge_screenshot        Capture the Mac screen so Claude can see the Forge window

Safety
  * Forge binds to 127.0.0.1 and this server talks to it over stdio, so nothing is exposed to the network.
  * Every POST, PUT, PATCH and DELETE requires confirm=true.
  * Endpoints that replace Forge's code or install system software are blocked outright (see BLOCKED).
  * Hugging Face write tokens are passed through to Forge only when the caller supplies them. They are not stored here.

Run manually:  python forge_mcp.py            (stdio, used by Claude desktop)
Environment:   FORGE_URL (default http://127.0.0.1:8765), FORGE_MCP_TIMEOUT seconds (default 120)
"""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx
from mcp.server.fastmcp import FastMCP, Image

FORGE_URL = os.environ.get("FORGE_URL", "http://127.0.0.1:8765").rstrip("/")
FORGE_TIMEOUT = float(os.environ.get("FORGE_MCP_TIMEOUT", "120"))
WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

# Endpoints the MCP never calls, whatever the arguments. They rewrite Forge's code,
# install system software, or open SSH access to other machines.
BLOCKED: tuple[tuple[str | None, re.Pattern[str]], ...] = (
    (None, re.compile(r"^/api/update/")),
    (None, re.compile(r"^/api/setup/install")),
    (None, re.compile(r"^/api/deps/install")),
    (None, re.compile(r"^/api/compute/ssh-setup")),
)

_client: httpx.Client | None = None


def client() -> httpx.Client:
    """Shared HTTP client for Forge. Tests replace this with a mock transport."""
    global _client
    if _client is None:
        _client = httpx.Client(base_url=FORGE_URL, timeout=FORGE_TIMEOUT)
    return _client


def _check_path(path: str) -> str:
    # Reject percent-encoding outright: Forge's router decodes it before matching, so an encoded
    # letter or dot segment could reach a blocked route or escape /api/ while the raw text looks safe.
    if (not path.startswith("/api/") or "://" in path or ".." in path or "\n" in path
            or "%" in path or "\\" in path):
        raise ValueError("Path must be a relative /api/... route, such as /api/jobs.")
    return path


def _check_blocked(method: str, path: str) -> None:
    # Match the decoded path too, so the blocklist sees what the server will route.
    candidates = {path, unquote(path)}
    for blocked_method, pattern in BLOCKED:
        if (blocked_method in (None, method)) and any(pattern.search(p) for p in candidates):
            raise PermissionError(
                f"{method} {path} is blocked for MCP access. It changes Forge's code or installs "
                "system software. Use the Forge app directly for that."
            )


def _unwrap(response: httpx.Response) -> Any:
    """Return parsed JSON, or raise a readable error that names the status and Forge's detail."""
    try:
        body = response.json()
    except ValueError:
        body = response.text
    if response.status_code >= 400:
        detail = body.get("detail", body) if isinstance(body, dict) else body
        raise RuntimeError(f"Forge returned HTTP {response.status_code}: {detail}")
    return body


def _request(method: str, path: str, body: Any = None, query: dict[str, Any] | None = None) -> Any:
    try:
        response = client().request(method, path, json=body, params=query or None)
    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"Forge is not reachable at {FORGE_URL}. Start it with run_forge.command, then retry."
        ) from exc
    except httpx.TimeoutException as exc:
        raise RuntimeError(f"Forge did not answer {method} {path} within {FORGE_TIMEOUT:.0f}s.") from exc
    return _unwrap(response)


def _require_confirm(method: str, path: str, confirm: bool) -> None:
    if method in WRITE_METHODS and not confirm:
        raise PermissionError(
            f"{method} {path} changes Forge's state. Call again with confirm=true to proceed."
        )


FORGE_MAX_CHARS = int(os.environ.get("FORGE_MCP_MAX_CHARS", "40000"))
TERMINAL_STATUSES = {"completed", "failed", "canceled"}


def _limit(value: Any) -> Any:
    """Keep large responses (such as full job logs) from flooding the chat. Say what was cut."""
    text = json.dumps(value, default=str)
    if len(text) <= FORGE_MAX_CHARS:
        return value
    return {
        "truncated": True,
        "total_chars": len(text),
        "shown_chars": FORGE_MAX_CHARS,
        "preview": text[:FORGE_MAX_CHARS],
        "note": "Response was cut. Narrow the request, or raise FORGE_MCP_MAX_CHARS.",
    }


def call_forge(method: str, path: str, body: Any = None, query: dict[str, Any] | None = None,
               confirm: bool = False) -> Any:
    method = method.upper()
    if method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
        raise ValueError(f"Unsupported method: {method}")
    path = _check_path(path)
    _check_blocked(method, path)
    _require_confirm(method, path, confirm)
    return _limit(_request(method, path, body=body, query=query))


mcp = FastMCP(
    "forge",
    instructions=(
        "Controls the local Forge app: status, jobs, datasets, training, exports, evaluations and "
        "Continuum projects. Use forge_routes to discover endpoints. Any change needs confirm=true "
        "after the user has agreed to it."
    ),
)


@mcp.tool()
def forge_status() -> Any:
    """Return Forge's health and status summary."""
    return call_forge("GET", "/api/status")


@mcp.tool()
def forge_routes(filter: str = "") -> list[str]:
    """List Forge API endpoints as 'METHOD /path - summary'. Filter by a substring such as 'dataset'."""
    schema = _request("GET", "/openapi.json")
    lines: list[str] = []
    for path, operations in sorted(schema.get("paths", {}).items()):
        if not path.startswith("/api/"):
            continue
        for method, op in operations.items():
            if method.upper() not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
                continue
            line = f"{method.upper()} {path} - {op.get('summary', '')}".rstrip(" -")
            if not filter or filter.lower() in line.lower():
                lines.append(line)
    return lines


@mcp.tool()
def forge_call(method: str, path: str, body: dict[str, Any] | None = None,
               query: dict[str, Any] | None = None, confirm: bool = False) -> Any:
    """Call any Forge /api/ endpoint. Writes (POST, PUT, PATCH, DELETE) need confirm=true.

    Use forge_routes first to find the path and body shape.
    """
    return call_forge(method, path, body=body, query=query, confirm=confirm)


@mcp.tool()
def forge_list_jobs() -> Any:
    """List Forge jobs and their current status."""
    return call_forge("GET", "/api/jobs")


@mcp.tool()
def forge_get_job(job_id: str) -> Any:
    """Return one job's status, progress, step count, loss and recent log lines."""
    return call_forge("GET", f"/api/jobs/{_safe_segment(job_id)}")


@mcp.tool()
def forge_control_job(job_id: str, action: str, confirm: bool = False) -> Any:
    """Pause, resume or cancel a job. Cancel needs confirm=true. Pause and resume are safe."""
    action = action.lower()
    if action not in {"pause", "resume", "cancel"}:
        raise ValueError("action must be pause, resume or cancel.")
    return call_forge("POST", f"/api/jobs/{_safe_segment(job_id)}/control",
                      body={"action": action}, confirm=confirm or action != "cancel")


@mcp.tool()
def forge_wait_job(job_id: str, timeout_seconds: int = 600, poll_seconds: int = 5) -> Any:
    """Wait for a job to finish (completed, failed or canceled), then return its final state.

    Returns early with timed_out=true if the timeout passes first, so you can check again later.
    Timeout is capped at 1800 seconds per call.
    """
    job_id = _safe_segment(job_id)
    deadline = time.monotonic() + min(max(timeout_seconds, 1), 1800)
    poll = min(max(poll_seconds, 1), 60)
    while True:
        job = _request("GET", f"/api/jobs/{job_id}")  # raw, so the status is never cut off
        status = str(job.get("status", "")) if isinstance(job, dict) else ""
        if status in TERMINAL_STATUSES:
            return {"timed_out": False, "job": job}
        if time.monotonic() + poll > deadline:
            return {"timed_out": True, "job": job}
        time.sleep(poll)


@mcp.tool()
def forge_start_training(body: dict[str, Any], confirm: bool = False) -> Any:
    """Start a training run with the POST /api/train body. Needs confirm=true.

    Use forge_routes('train') and the Forge UI's Train page to confirm the fields first.
    """
    return call_forge("POST", "/api/train", body=body, confirm=confirm)


@mcp.tool()
def forge_start_export(body: dict[str, Any], confirm: bool = False) -> Any:
    """Start an export with the POST /api/export body. Needs confirm=true.

    Hugging Face publishing needs a write token in the body. It is sent to Forge only.
    """
    return call_forge("POST", "/api/export", body=body, confirm=confirm)


@mcp.tool()
def forge_screenshot(max_width: int = 1600) -> Image:
    """Capture the Mac's main screen (macOS only) so Claude can see the Forge window.

    Needs Screen Recording permission for the app that launched this server, granted in
    System Settings > Privacy & Security > Screen & System Audio Recording.
    """
    if platform.system() != "Darwin":
        raise RuntimeError("Screenshots are available only on macOS.")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "screen.png"
        result = subprocess.run(["screencapture", "-x", "-t", "png", str(target)],
                                capture_output=True, text=True, timeout=20)
        if result.returncode != 0 or not target.exists():
            raise RuntimeError(
                "screencapture failed. Check Screen Recording permission. "
                f"{result.stderr.strip()}"
            )
        if max_width and max_width > 0:
            _downscale(target, max_width)
        # Read the bytes now: the temp folder is removed when this block exits.
        return Image(data=target.read_bytes(), format="png")


def _downscale(path: Path, max_width: int) -> None:
    """Shrink the PNG with sips (ships with macOS) so the screenshot stays small."""
    subprocess.run(["sips", "--resampleWidth", str(max_width), str(path)],
                   capture_output=True, text=True, timeout=20)


def _safe_segment(value: str) -> str:
    # IDs become one URL path segment. Bare dot segments are normalized by
    # HTTP clients/servers and can change the route instead of naming a job.
    if value in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9._-]{1,200}", value or ""):
        raise ValueError("Invalid id.")
    return value


if __name__ == "__main__":
    mcp.run()

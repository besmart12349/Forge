from __future__ import annotations

from contextlib import asynccontextmanager
import json
import os
import queue
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import PersistentSettings, SettingsUnavailable, default_home
from .harness import PersistentHarness, PersistentHarnessError
from .dream import DreamEngine, DreamError, DreamBusyError, DreamExhaustedError
from .perseverance import PerseveranceExecutor, PerseveranceError, PerseveranceBusy
from .providers import ProviderError, ProviderRegistry
from .store import PersistentStore
from .workflows import AutomationScheduler
from .multimodal import (
    MultimodalInputError, content_text, encode_task_messages, normalize_content,
    normalize_messages,
)

HOME = default_home()
SETTINGS_PATH = HOME / "settings.json"
STORE = PersistentStore(HOME)
PROVIDERS = ProviderRegistry(HOME / "providers.json")


def get_settings() -> PersistentSettings:
    try:
        return PersistentSettings.load(SETTINGS_PATH)
    except ValueError as exc:
        raise SettingsUnavailable(
            f"Continuum settings file {SETTINGS_PATH} is unreadable or invalid: {exc}. "
            "Fix or remove the file, then retry."
        ) from exc


def save_settings(changes: dict[str, Any]) -> PersistentSettings:
    updated = get_settings().update(changes)
    updated.save(SETTINGS_PATH)
    return updated


HARNESS = PersistentHarness(STORE, get_settings, PROVIDERS)
DREAM = DreamEngine(STORE, get_settings, PROVIDERS)
PERSEVERANCE = PerseveranceExecutor(STORE, get_settings, PROVIDERS, DREAM)
SCHEDULER = AutomationScheduler(STORE, get_settings)


class ChatBody(BaseModel):
    message: str | list[dict[str, Any]]
    history: list[dict[str, Any]] = Field(default_factory=list, max_length=20)
    provider_id: str | None = Field(default=None, min_length=2, max_length=64)
    model: str | None = Field(default=None, min_length=1, max_length=240)


class PerseveranceRequestBody(BaseModel):
    mode: Literal["balanced", "unlimited"]

    model_config = {"extra": "forbid"}


class OpenAIMessageBody(BaseModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[dict[str, Any]]


class OpenAIChatCompletionBody(BaseModel):
    model: str | None = Field(default=None, min_length=1, max_length=240)
    messages: list[OpenAIMessageBody] = Field(min_length=1, max_length=40)
    stream: bool = False
    perseverance: PerseveranceRequestBody | None = None
    title: str | None = Field(default=None, min_length=1, max_length=160)


class TaskCreateBody(BaseModel):
    title: str = Field(min_length=1, max_length=160)
    prompt: str = Field(min_length=1, max_length=12000)
    perseverance_mode: Literal["off", "balanced", "unlimited"] = "balanced"
    duration_seconds: int | None = Field(default=None, ge=60, le=604800)
    system_prompt: str | None = Field(default=None, max_length=12000)
    model: str | None = Field(default=None, max_length=240)


class TaskCheckpointBody(BaseModel):
    checkpoint: dict[str, Any]
    expected_revision: int | None = Field(default=None, ge=1)


class TaskTransitionBody(BaseModel):
    # "running" is deliberately absent: a running task must hold a worker lease, which
    # only /start or /run can acquire. A bare transition would leave a "running" task
    # that no worker owns.
    status: Literal["queued", "paused", "completed", "failed", "cancelled"]
    result: str | None = Field(default=None, max_length=12000)
    error: str | None = Field(default=None, max_length=2000)
    expected_revision: int | None = Field(default=None, ge=1)


class MemoryBody(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    tags: list[str] = Field(default_factory=list, max_length=12)


class ReminderBody(BaseModel):
    due_at: str = Field(min_length=10, max_length=80)
    message: str = Field(min_length=1, max_length=1000)


@asynccontextmanager
async def lifespan(_: FastAPI):
    SCHEDULER.start()
    # Reattach host workers to interrupted long-running tasks. Active leases are
    # respected; the background runner waits for expiry before reclaiming them.
    for task in STORE.list_recoverable_tasks():
        PERSEVERANCE.start_background(task["id"])
    try:
        yield
    finally:
        SCHEDULER.stop()


app = FastAPI(
    title="Continuum Runtime",
    version="0.2.0",
    description="Model-independent runtime for Recursive models: providers, memory, tools, and always-on workflows.",
    lifespan=lifespan,
)


@app.exception_handler(SettingsUnavailable)
def _settings_unavailable(_request, exc: SettingsUnavailable) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc), "error": "settings_unavailable"})


@app.get("/health")
def health() -> dict:
    try:
        settings = get_settings()
    except SettingsUnavailable as exc:
        # Health must stay reachable so a damaged settings file can be diagnosed.
        return {"ok": False, "settings_error": str(exc), "provider_connected": False, "model_ready": False}
    connected = False
    model_ready = False
    error = None
    selected_model = settings.model
    try:
        profile = PROVIDERS.get(settings.provider_id)
        client = PROVIDERS.client(settings.provider_id)
        selected_model = settings.model or client.model
        models = client.list_models()
        connected = True
        model_ready = (selected_model in models or (not selected_model.endswith(":latest") and selected_model + ":latest" in models)) if selected_model else False
        provider_type = profile["type"]
    except (ProviderError, ValueError) as exc:
        error = str(exc)
        provider_type = None
    return {
        "ok": True,
        "company": "Persistent",
        "model_family": "Recursive",
        "agent_architecture": "Continuum",
        "training_engine": "Forge",
        "provider_id": settings.provider_id,
        "provider_type": provider_type,
        "provider_connected": connected,
        "model": selected_model,
        "model_ready": model_ready,
        "provider_error": error,
        "timezone": settings.timezone,
        "scheduler_running": bool(SCHEDULER._thread and SCHEDULER._thread.is_alive()),
    }


@app.get("/api/modalities")
def modalities() -> dict:
    """Report adapter-level modalities without claiming unknown backend support."""
    settings = get_settings()
    try:
        profile = PROVIDERS.get(settings.provider_id)
        client = PROVIDERS.client(settings.provider_id)
    except (ProviderError, ValueError) as exc:
        raise HTTPException(503, str(exc)) from exc
    model = settings.model or client.model
    # Audio is advertised only where the route is known to accept it. Ollama's audio route
    # depends on the installed version and model, so it is not claimed here.
    audio_available = profile["type"] != "ollama"
    adapter_modalities = ["text", "image"] + (["audio"] if audio_available else []) + ["video_frames"]
    if profile["type"] == "ollama":
        audio_note = (
            "Audio is routed through Ollama's OpenAI-compatible /v1/chat/completions endpoint "
            "using input_audio. The installed Ollama version and selected Gemma 4 audio-capable "
            "variant must support this path."
        )
    else:
        audio_note = (
            "The OpenAI-compatible adapter forwards input_audio content blocks unchanged. "
            "The selected model server must implement Gemma 4 audio input."
        )
    gemma_audio_variant = any(tag in (model or "").lower() for tag in ("e2b", "e4b", "12b"))
    return {
        "model": model,
        "provider_id": settings.provider_id,
        "provider_type": profile["type"],
        "adapter_modalities": adapter_modalities,
        "audio_adapter_available": audio_available,
        "gemma4_audio_variant_detected": gemma_audio_variant,
        "backend_capability_check": "required",
        "audio_note": audio_note,
        "video_transport": "ordered image frames with timestamps; max 60 frames and 60 seconds",
        "durable_tasks": "media files are stored locally and reloaded for each Perseverance instance",
    }


@app.get("/api/settings")
def read_settings() -> dict:
    from dataclasses import asdict
    return asdict(get_settings())


@app.put("/api/settings")
def write_settings(body: dict[str, Any]) -> dict:
    from dataclasses import asdict
    try:
        # Validate the selected provider before persisting settings.
        current = get_settings()
        selected = body.get("provider_id", current.provider_id)
        PROVIDERS.get(selected)
        changes = dict(body)
        if selected != current.provider_id and "model" not in changes:
            changes["model"] = ""
        updated = save_settings(changes)
        # Keep model selection flexible: blank means the profile's default model.
        return asdict(updated)
    except (ValueError, ProviderError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/providers")
def list_providers() -> dict:
    try:
        return PROVIDERS.list()
    except ValueError as exc:
        raise HTTPException(500, str(exc)) from exc


@app.put("/api/providers/{provider_id}")
def upsert_provider(provider_id: str, body: dict[str, Any], make_default: bool = False) -> dict:
    profile = dict(body)
    if profile.get("id") not in {None, provider_id}:
        raise HTTPException(400, "Provider id in the URL and body must match.")
    profile["id"] = provider_id
    try:
        saved = PROVIDERS.upsert(profile, make_default=make_default)
        if make_default:
            save_settings({"provider_id": provider_id, "model": ""})
        return {
            "provider": saved,
            "api_key_configured": bool(saved.get("api_key_env") and os.environ.get(saved["api_key_env"])),
        }
    except (ValueError, ProviderError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/providers/{provider_id}/default")
def set_default_provider(provider_id: str) -> dict:
    try:
        PROVIDERS.set_default(provider_id)
        settings = save_settings({"provider_id": provider_id, "model": ""})
        return {"default_provider": provider_id, "model": settings.model}
    except (ValueError, ProviderError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/providers/{provider_id}")
def delete_provider(provider_id: str) -> dict:
    if get_settings().provider_id == provider_id:
        raise HTTPException(409, "Select another active provider before deleting this profile.")
    try:
        deleted = PROVIDERS.delete(provider_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not deleted:
        raise HTTPException(404, "Provider profile not found.")
    return {"deleted": True, "provider_id": provider_id}


@app.get("/api/providers/{provider_id}/models")
def list_provider_models(provider_id: str) -> dict:
    try:
        client = PROVIDERS.client(provider_id)
        return {"provider_id": provider_id, "models": client.list_models()}
    except ProviderError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.post("/api/chat")
def chat(body: ChatBody) -> dict:
    try:
        message = normalize_content(body.message)
        history = []
        for item in body.history[-20:]:
            if not isinstance(item, dict):
                raise MultimodalInputError("Chat history entries must be message objects.")
            history.append({
                "role": item.get("role"),
                "content": normalize_content(item.get("content")),
            })
        return HARNESS.chat(message, history, body.provider_id, body.model)
    except (ValueError, MultimodalInputError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except PersistentHarnessError as exc:
        raise HTTPException(502, str(exc)) from exc


def _openai_chunk(task_id: str, model: str, delta: dict[str, Any], finish_reason: str | None = None, seq: int | None = None) -> str:
    payload = {
        "id": "chatcmpl-" + task_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    prefix = f"id: {seq}\n" if seq is not None else ""
    return prefix + "data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n\n"


def _event_sse(event_type: str, data: dict[str, Any], seq: int | None = None) -> str:
    prefix = f"id: {seq}\n" if seq is not None else ""
    return prefix + "event: " + event_type + "\ndata: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n\n"


def _stream_plain_completion(client, model: str, messages: list[dict[str, str]]):
    events: queue.Queue = queue.Queue(maxsize=128)
    cancelled = threading.Event()

    def put(item) -> bool:
        # Never block forever on a full queue after the client has gone away.
        while not cancelled.is_set():
            try:
                events.put(item, timeout=1)
                return True
            except queue.Full:
                continue
        return False

    def on_delta(delta: str) -> None:
        if not put(("delta", delta)):
            raise RuntimeError("Client disconnected.")

    def produce() -> None:
        try:
            put(("done", client.stream_chat(model, messages, timeout=180, on_delta=on_delta)))
        except Exception as exc:
            put(("error", str(exc)[:1000]))

    threading.Thread(target=produce, name="continuum-openai-stream", daemon=True).start()

    def generate():
        try:
            yield _openai_chunk("ordinary", model, {"role": "assistant"})
            while True:
                try:
                    kind, value = events.get(timeout=15)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                if kind == "delta":
                    yield _openai_chunk("ordinary", model, {"content": value})
                elif kind == "error":
                    yield "data: " + json.dumps({"error": {"message": value, "type": "provider_error"}}, ensure_ascii=False) + "\n\n"
                    yield "data: [DONE]\n\n"
                    return
                else:
                    if value.get("tool_calls"):
                        yield "data: " + json.dumps({"error": {"message": "The configured model attempted tools, but this endpoint does not execute model-requested tools.", "type": "tool_call_rejected"}}) + "\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    yield _openai_chunk("ordinary", model, {}, "stop")
                    yield "data: [DONE]\n\n"
                    return
        finally:
            cancelled.set()

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _stream_task_completion(task_id: str, model: str, after_seq: int = 0):
    def generate():
        cursor = max(0, after_seq)
        bounds = STORE.task_event_bounds(task_id)
        if bounds["first_seq"] is not None and cursor < bounds["first_seq"] - 1:
            yield ": continuum-event-gap;available-from=" + str(bounds["first_seq"]) + "\n\n"
            cursor = bounds["first_seq"] - 1

        assembled = ""
        last_heartbeat = time.monotonic()
        paused_since = None
        yield _openai_chunk(task_id, model, {"role": "assistant"})

        while True:
            events = STORE.list_task_events(task_id, after_seq=cursor, limit=200)
            for event in events:
                cursor = event["seq"]
                kind = event["event_type"]
                data = event["data"]

                if kind == "stream.reset":
                    error = {
                        "error": {
                            "message": "The provisional output stream was reset. Fetch the validated task result from the task endpoint.",
                            "type": "continuum_stream_reset",
                            "task_id": task_id,
                        }
                    }
                    yield "data: " + json.dumps(error, ensure_ascii=False) + "\n\n"
                    yield "data: [DONE]\n\n"
                    return

                if kind == "message.delta":
                    delta = data.get("delta", "")
                    if isinstance(delta, str) and delta:
                        assembled += delta
                        yield _openai_chunk(task_id, model, {"content": delta}, seq=event["seq"])
                    last_heartbeat = time.monotonic()
                    continue

                if kind == "task.completed":
                    result = data.get("result", "")
                    if not isinstance(result, str) or not result:
                        result = (STORE.get_task(task_id) or {}).get("result") or ""
                    if result != assembled:
                        if result.startswith(assembled):
                            missing = result[len(assembled):]
                        else:
                            error = {
                                "error": {
                                    "message": "The provisional stream diverged from the committed result. Fetch the task snapshot.",
                                    "type": "continuum_stream_mismatch",
                                    "task_id": task_id,
                                }
                            }
                            yield "data: " + json.dumps(error, ensure_ascii=False) + "\n\n"
                            yield "data: [DONE]\n\n"
                            return
                        if missing:
                            yield _openai_chunk(task_id, model, {"content": missing}, seq=event["seq"])
                            assembled = result
                    yield _openai_chunk(task_id, model, {}, "stop")
                    yield "data: [DONE]\n\n"
                    return

                if kind in {"task.failed", "task.cancelled"}:
                    error = {
                        "error": {
                            "message": data.get("error") or data.get("reason") or "Continuum task did not complete.",
                            "type": kind.replace(".", "_"),
                            "task_id": task_id,
                        }
                    }
                    yield "data: " + json.dumps(error, ensure_ascii=False) + "\n\n"
                    yield "data: [DONE]\n\n"
                    return

                last_heartbeat = time.monotonic()

            if len(events) >= 200:
                continue

            task = STORE.get_task(task_id)
            if task is None:
                error = {"error": {"message": "Task no longer exists.", "type": "continuum_task_missing", "task_id": task_id}}
                yield "data: " + json.dumps(error, ensure_ascii=False) + "\n\n"
                yield "data: [DONE]\n\n"
                return

            if task["status"] in {"completed", "failed", "cancelled"}:
                if task["status"] == "completed":
                    result = task.get("result") or ""
                    if result and result.startswith(assembled):
                        missing = result[len(assembled):]
                        if missing:
                            yield _openai_chunk(task_id, model, {"content": missing})
                        yield _openai_chunk(task_id, model, {}, "stop")
                    else:
                        error = {"error": {"message": "Task completed but stream replay is inconsistent. Fetch the task snapshot.", "type": "continuum_stream_mismatch", "task_id": task_id}}
                        yield "data: " + json.dumps(error, ensure_ascii=False) + "\n\n"
                else:
                    error = {
                        "error": {
                            "message": task.get("last_error") or task.get("pause_reason") or "Continuum task failed.",
                            "type": "continuum_" + task["status"],
                            "task_id": task_id,
                        }
                    }
                    yield "data: " + json.dumps(error, ensure_ascii=False) + "\n\n"
                yield "data: [DONE]\n\n"
                return

            if task["status"] == "paused":
                if PERSEVERANCE.worker_active(task_id):
                    paused_since = None
                else:
                    if paused_since is None:
                        paused_since = time.monotonic()
                    elif time.monotonic() - paused_since >= 1.5:
                        error = {
                            "error": {
                                "message": task.get("pause_reason") or "Continuum task paused before completion.",
                                "type": "continuum_paused",
                                "task_id": task_id,
                                "task_url": "/api/tasks/" + task_id,
                                "events_url": "/api/tasks/" + task_id + "/events",
                            }
                        }
                        yield "data: " + json.dumps(error, ensure_ascii=False) + "\n\n"
                        yield "data: [DONE]\n\n"
                        return
            else:
                paused_since = None

            if time.monotonic() - last_heartbeat >= 15:
                yield ": keep-alive\n\n"
                last_heartbeat = time.monotonic()
            time.sleep(0.25)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Continuum-Task-ID": task_id,
            "X-Continuum-Events-URL": "/api/tasks/" + task_id + "/events",
        },
    )


@app.post("/v1/chat/completions")
def openai_chat_completions(body: OpenAIChatCompletionBody):
    settings = get_settings()
    try:
        client = PROVIDERS.client(settings.provider_id)
        model = body.model or settings.model or client.model
        if not model:
            raise HTTPException(
                400,
                "No model is configured. Set a model in Continuum settings or include model in the request.",
            )
        try:
            messages = normalize_messages([item.model_dump() for item in body.messages])
        except MultimodalInputError as exc:
            raise HTTPException(400, str(exc)) from exc

        if body.perseverance is None:
            if body.stream:
                return _stream_plain_completion(client, model, messages)
            response = client.chat(
                model, messages, tools=None,
                timeout=min(max(int(settings.request_timeout), 10), 240),
            )
            if response.get("tool_calls"):
                raise HTTPException(
                    502,
                    "The model attempted tool calls, but this endpoint does not execute model-requested tools.",
                )
            return {
                "id": "chatcmpl-" + str(uuid.uuid4().hex),
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": response.get("content", "")},
                    "finish_reason": "stop",
                }],
            }

        system_parts = [
            item["content"] for item in messages
            if item["role"] in {"system", "developer"}
        ]
        user_messages = [
            item for item in messages if item["role"] in {"user", "assistant"}
        ]
        if not any(item["role"] == "user" for item in user_messages):
            raise HTTPException(400, "A perseverance request must include at least one user message.")
        system_prompt = "\n\n".join(system_parts) if system_parts else settings.user_system_prompt
        if len(system_prompt) > 12000:
            raise HTTPException(400, "Combined system and developer instructions exceed 12000 characters.")
        transcript_chars = sum(
            len(content_text(item.get("content"))) for item in user_messages
        )
        if transcript_chars > 12000:
            raise HTTPException(400, "Multimodal conversation text exceeds the 12000-character task limit.")
        try:
            durable_messages = normalize_messages(user_messages, persist_media=True)
            prompt = encode_task_messages(durable_messages)
        except MultimodalInputError as exc:
            raise HTTPException(400, str(exc)) from exc
        if len(prompt.encode("utf-8")) > 192 * 1024:
            raise HTTPException(400, "Multimodal task metadata exceeds the durable task input limit.")
        last_user = next(
            content_text(item["content"])
            for item in reversed(user_messages) if item["role"] == "user"
        )
        title = (body.title or last_user[:150] or "Multimodal Continuum request").strip()
        # Transcripts are not work descriptions: never infer a deadline from their text.
        task = STORE.create_task(
            title, prompt, body.perseverance.mode, None, system_prompt, model,
            auto_start=True, infer_duration=False,
        )
        STORE.append_task_event(task["id"], "request.accepted", {
            "model": model, "mode": body.perseverance.mode, "stream": body.stream,
        })
        PERSEVERANCE.start_background(task["id"])
        if body.stream:
            return _stream_task_completion(task["id"], model)
        return JSONResponse(status_code=202, content={
            "id": task["id"], "object": "continuum.task", "status": "started",
            "model": model, "perseverance": {"mode": body.perseverance.mode},
            "task_url": "/api/tasks/" + task["id"],
            "events_url": "/api/tasks/" + task["id"] + "/events",
        })
    except HTTPException:
        raise
    except ProviderError as exc:
        raise HTTPException(502, str(exc)) from exc
    except (ValueError, KeyError, MultimodalInputError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/tasks")
def list_tasks(status: str | None = None) -> dict:
    try:
        return {"tasks": STORE.list_tasks(status=status)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/tasks")
def create_task(body: TaskCreateBody) -> dict:
    try:
        return STORE.create_task(
            body.title, body.prompt, body.perseverance_mode,
            body.duration_seconds,
            body.system_prompt if body.system_prompt is not None else get_settings().user_system_prompt,
            body.model or "",
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str) -> dict:
    task = STORE.get_task(task_id)
    if task is None:
        raise HTTPException(404, "Task not found.")
    return task


@app.get("/api/tasks/{task_id}/events")
def stream_task_events(task_id: str, after: int = 0, last_event_id: int = Header(0, alias="Last-Event-ID")):
    if after < 0 or last_event_id < 0:
        raise HTTPException(400, "Event cursor must be non-negative.")
    if STORE.get_task(task_id) is None:
        raise HTTPException(404, "Task not found.")
    cursor = max(after, last_event_id)

    def generate():
        nonlocal cursor
        last_heartbeat = time.monotonic()
        bounds = STORE.task_event_bounds(task_id)
        if bounds["first_seq"] is not None and cursor < bounds["first_seq"] - 1:
            yield _event_sse("continuum.gap", {
                "task_id": task_id, "requested_after": cursor,
                "available_from": bounds["first_seq"], "last_available": bounds["last_seq"],
                "message": "Older events were pruned. Fetch the task snapshot before continuing.",
            }, bounds["first_seq"] - 1)
            cursor = bounds["first_seq"] - 1
        while True:
            events = STORE.list_task_events(task_id, after_seq=cursor, limit=200)
            for event in events:
                cursor = event["seq"]
                yield _event_sse(event["event_type"], event["data"], event["seq"])
                last_heartbeat = time.monotonic()
            if len(events) >= 200:
                continue
            task = STORE.get_task(task_id)
            if task is None or task["status"] in {"completed", "failed", "cancelled"}:
                return
            if task["status"] == "paused" and not PERSEVERANCE.worker_active(task_id):
                if not str(task.get("pause_reason") or "").startswith("Execution slice"):
                    return
                if time.monotonic() - last_heartbeat >= 2:
                    return
            if time.monotonic() - last_heartbeat >= 15:
                yield ": keep-alive\n\n"
                last_heartbeat = time.monotonic()
            time.sleep(0.25)

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.put("/api/tasks/{task_id}/checkpoint")
def save_task_checkpoint(task_id: str, body: TaskCheckpointBody) -> dict:
    try:
        task = STORE.save_task_checkpoint(task_id, body.checkpoint, body.expected_revision)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if task is None:
        raise HTTPException(409, "Task is missing, not running, or its revision changed. Refresh before retrying.")
    return task


@app.post("/api/tasks/{task_id}/transition")
def transition_task(task_id: str, body: TaskTransitionBody) -> dict:
    try:
        task = STORE.transition_task(
            task_id, body.status, body.result, body.error, body.expected_revision,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if task is None:
        if STORE.get_task(task_id) is None:
            raise HTTPException(404, "Task not found.")
        raise HTTPException(409, "Task revision changed. Refresh before retrying.")
    return task


@app.post("/api/tasks/{task_id}/start", status_code=202)
def start_task(task_id: str) -> dict:
    task = STORE.get_task(task_id)
    if task is None:
        raise HTTPException(404, "Task not found.")
    if task["status"] in {"completed", "failed", "cancelled"}:
        raise HTTPException(409, f"Task is {task['status']} and cannot be started.")
    task = STORE.enable_task_autostart(task_id)
    if task is None:
        raise HTTPException(404, "Task not found.")
    started = PERSEVERANCE.start_background(task_id)
    if not started:
        raise HTTPException(409, "A background Perseverance worker is already active for this task.")
    return {"status": "started", "task_id": task_id, "message": "Continuum will resume bounded model instances until completion, deadline, cancellation, or a genuine pause."}


@app.post("/api/tasks/{task_id}/run")
def run_task(task_id: str) -> dict:
    try:
        STORE.enable_task_autostart(task_id)
        return PERSEVERANCE.run(task_id)
    except KeyError as exc:
        raise HTTPException(404, "Task not found.") from exc
    except PerseveranceBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except PerseveranceError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/tasks/{task_id}/dream")
def run_task_dream(task_id: str) -> dict:
    try:
        return DREAM.run(task_id)
    except KeyError as exc:
        raise HTTPException(404, "Task not found.") from exc
    except DreamBusyError as exc:
        raise HTTPException(409, str(exc)) from exc
    except DreamExhaustedError as exc:
        raise HTTPException(429, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    except DreamError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/api/tasks/{task_id}/dream")
def get_task_dream(task_id: str) -> dict:
    if STORE.get_task(task_id) is None:
        raise HTTPException(404, "Task not found.")
    dream = DREAM.get(task_id)
    return {"dream": dream}


@app.get("/api/memories")
def list_memories() -> dict:
    settings = get_settings()
    return {"enabled": settings.memory_enabled, "memories": STORE.list_memories() if settings.memory_enabled else []}


@app.post("/api/memories")
def add_memory(body: MemoryBody) -> dict:
    if not get_settings().memory_enabled:
        raise HTTPException(409, "Continuum memory is disabled in settings.")
    try:
        return STORE.add_memory(body.content, body.tags)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/memories/{memory_id}")
def delete_memory(memory_id: str) -> dict:
    if not STORE.delete_memory(memory_id):
        raise HTTPException(404, "Memory not found.")
    return {"deleted": True, "id": memory_id}


@app.get("/api/automations")
def list_automations() -> dict:
    return {"automations": STORE.list_automations()}


@app.post("/api/automations")
def create_automation(body: ReminderBody) -> dict:
    try:
        due_at = datetime.fromisoformat(body.due_at.replace("Z", "+00:00"))
        if due_at.tzinfo is None or due_at.utcoffset() is None:
            raise ValueError("due_at must include a timezone offset.")
        return STORE.create_reminder(due_at, body.message, get_settings().timezone)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/automations/{automation_id}/cancel")
def cancel_automation(automation_id: str) -> dict:
    cancelled = STORE.cancel_automation(automation_id)
    if not cancelled:
        raise HTTPException(404, "No pending reminder with that ID.")
    return {"cancelled": True, "id": automation_id}


@app.get("/api/events")
def list_events() -> dict:
    return {"events": STORE.list_events()}

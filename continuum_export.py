"""Portable, opt-in Continuum model bundle builder and verifier."""
from __future__ import annotations
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
PROTOCOL = {
    "schema_version": 1,
    "name": "Continuum Control Protocol",
    "version": "1.1",
    "envelope": {"continuum": "1", "action": ["continue", "checkpoint", "done", "pause", "dream"], "payload": "object"},
    "actions": {
        "continue": "Request another model instance after saving a changed checkpoint.",
        "checkpoint": "Persist changed structured progress, then allow another model instance if policy permits.",
        "done": "Submit a final result for host validation and completion.",
        "pause": "Yield execution and wait for user input or an explicit resume.",
        "dream": "Submit a final result and request one separate bounded Dream reflection.",
    },
    "payload_contracts": {
        "continue": {"required": [], "optional": ["message", "checkpoint"], "checkpoint_type": "object", "message_max_chars": 1000, "one_of_required": ["message", "checkpoint"]},
        "checkpoint": {"required": [], "optional": ["checkpoint", "message"], "checkpoint_type": "object", "message_max_chars": 1000, "one_of_required": ["checkpoint", "message"]},
        "done": {"required": ["result"], "optional": ["checkpoint"], "result_type": "string", "result_max_chars": 12000},
        "pause": {"required": ["reason"], "optional": ["checkpoint"], "reason_type": "string", "reason_max_chars": 1000},
        "dream": {"required": ["result"], "optional": ["checkpoint"], "result_type": "string", "result_max_chars": 12000},
    },
    "limits": {"max_payload_bytes": 16384, "runtime_enforces_call_and_time_budgets": True, "model_cannot_extend_budgets": True},
    "host_authority": "The host validates requests and owns persistence, scheduling, permissions, tools, and execution.",
    "streaming": {
        "transport": "Server-Sent Events",
        "request_endpoint": "/v1/chat/completions",
        "opt_in_field": "perseverance",
        "stream_flag": "stream",
        "events": ["request.accepted", "task.started", "instance.started", "instance.completed", "status.delta", "progress.delta", "message.delta", "message.commit", "checkpoint.saved", "task.paused", "task.completed", "task.failed", "stream.reset"],
        "resume_endpoint": "/api/tasks/{task_id}/events",
        "resume_cursor": "Last-Event-ID",
        "openai_stream_frames": "OpenAI-compatible data chunks only",
        "lifecycle_stream": "companion SSE events endpoint",
        "text_deltas_are_provisional": True,
        "commit_required_before_treating_result_as_final": True
    },
}
REQUEST_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://persistent.ai/continuum/request.schema.json",
    "title": "Continuum-aware chat completion request",
    "description": "OpenAI-compatible chat request. Omit perseverance for ordinary one-shot inference; add it to opt into durable multi-instance execution.",
    "type": "object",
    "properties": {
        "model": {"type": "string", "minLength": 1, "maxLength": 240},
        "messages": {
            "type": "array", "minItems": 1, "maxItems": 40,
            "items": {
                "type": "object", "required": ["role", "content"],
                "properties": {
                    "role": {"type": "string", "enum": ["system", "developer", "user", "assistant"]},
                    "content": {"type": "string", "minLength": 1, "maxLength": 12000}
                },
                "additionalProperties": False
            }
        },
        "stream": {"type": "boolean", "default": False},
        "title": {"type": "string", "minLength": 1, "maxLength": 160},
        "perseverance": {
            "type": "object",
            "required": ["mode"],
            "properties": {"mode": {"type": "string", "enum": ["balanced", "unlimited"]}},
            "additionalProperties": False
        }
    },
    "required": ["messages"],
    "additionalProperties": True
}

BRIDGE = r'''"""Strict Continuum control parser. It never executes actions or mutates state."""
from __future__ import annotations
import json
from typing import Any

ACTIONS = frozenset({"continue", "checkpoint", "done", "pause", "dream"})
MAX_PAYLOAD_BYTES = 16384


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key.")
        result[key] = value
    return result


def _valid_payload(action: str, payload: dict[str, Any]) -> bool:
    if action in {"continue", "checkpoint"}:
        if set(payload) - {"message", "checkpoint"}:
            return False
        if not payload or ("message" not in payload and "checkpoint" not in payload):
            return False
        if "message" in payload:
            if list(payload)[0] != "message":
                return False
            if not isinstance(payload["message"], str) or not payload["message"].strip() or len(payload["message"]) > 1000:
                return False
        if "checkpoint" in payload and not isinstance(payload["checkpoint"], dict):
            return False
        return True
    if action in {"done", "dream"}:
        if set(payload) - {"result", "checkpoint"} or "result" not in payload:
            return False
        if list(payload)[0] != "result":
            return False
        if not isinstance(payload["result"], str) or not payload["result"].strip() or len(payload["result"]) > 12000:
            return False
        return "checkpoint" not in payload or isinstance(payload["checkpoint"], dict)
    if action == "pause":
        if set(payload) - {"reason", "checkpoint"} or "reason" not in payload:
            return False
        if list(payload)[0] != "reason":
            return False
        if not isinstance(payload["reason"], str) or not payload["reason"].strip() or len(payload["reason"]) > 1000:
            return False
        return "checkpoint" not in payload or isinstance(payload["checkpoint"], dict)
    return False


def parse_control_message(text: str) -> dict[str, Any] | None:
    """Parse a complete envelope. Parsing never executes any control action."""
    if not isinstance(text, str) or len(text) > 24000:
        return None
    candidate = text.strip()
    fence = chr(96) * 3
    if candidate.startswith(fence + "json") and candidate.endswith(fence):
        candidate = candidate[7:-3].strip()
    try:
        value = json.loads(candidate, object_pairs_hook=_unique_object)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or set(value) != {"continuum", "action", "payload"}:
        return None
    if list(value) != ["continuum", "action", "payload"]:
        return None
    action = value.get("action")
    if value.get("continuum") != "1" or not isinstance(action, str) or action not in ACTIONS:
        return None
    payload = value.get("payload")
    if not isinstance(payload, dict):
        return None
    try:
        size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError):
        return None
    if size > MAX_PAYLOAD_BYTES or not _valid_payload(action, payload):
        return None
    return {"action": action, "payload": payload}


def system_contract() -> str:
    return (
        "Under a Continuum-aware host, emit exactly one JSON object with keys continuum='1', action, and payload. "
        "Allowed actions are continue, checkpoint, done, pause, and dream. Keep top-level key order exactly "
        "continuum, action, payload. Put the visible string first in payload: message for continue/checkpoint, "
        "result for done/dream, reason for pause. continue/checkpoint accepts message (1-1000 chars) and/or "
        "checkpoint (object), with at least one required. done/dream requires result (1-12000 chars); pause "
        "requires reason (1-1000 chars). Optional checkpoint must be an object. Do not add fields. "
        "The host validates the entire envelope before committing anything. Streamed message deltas are provisional "
        "until the host commits the result and emits task.completed on the companion task-events stream. If stream.reset "
        "or task.failed occurs, clients must discard provisional text and fetch the task snapshot. The OpenAI-compatible "
        "token stream contains only standard chat-completion data frames; progress and lifecycle events use the separate "
        "GET /api/tasks/{task_id}/events stream. The host owns budgets, persistence, retries, permissions, tools, and scheduling."
    )
'''
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_continuum_bundle(bundle: str | Path) -> dict[str, Any]:
    root = Path(bundle)
    names = ("manifest.json", "protocol.json", "request.schema.json", "bridge.py", "MODEL_CONTRACT.md")
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise ValueError("Continuum bundle is incomplete: " + ", ".join(missing))
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
        schema = json.loads((root / "request.schema.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Continuum bundle contains invalid JSON metadata.") from exc
    if not all(isinstance(item, dict) for item in (manifest, protocol, schema)):
        raise ValueError("Continuum metadata files must contain JSON objects.")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported Continuum bundle manifest schema.")
    if protocol.get("schema_version") != SCHEMA_VERSION or protocol.get("name") != "Continuum Control Protocol":
        raise ValueError("Continuum protocol identity mismatch.")
    if protocol.get("version") not in {"1.0", "1.1"}:
        raise ValueError("Unsupported Continuum protocol version.")
    envelope = protocol.get("envelope")
    if not isinstance(envelope, dict) or envelope.get("continuum") != "1" or envelope.get("payload") != "object":
        raise ValueError("Continuum control envelope is incompatible.")
    if envelope.get("action") != ["continue", "checkpoint", "done", "pause", "dream"]:
        raise ValueError("Continuum action set is incompatible.")
    properties = schema.get("properties")
    if not isinstance(properties, dict) or schema.get("type") != "object":
        raise ValueError("Continuum request schema is invalid.")
    messages = properties.get("messages")
    perseverance = properties.get("perseverance")
    if not isinstance(messages, dict) or messages.get("type") != "array":
        raise ValueError("Continuum request schema is missing messages.")
    if not isinstance(perseverance, dict) or perseverance.get("type") != "object":
        raise ValueError("Continuum request schema is missing the opt-in perseverance field.")
    mode_enum = perseverance.get("properties", {}).get("mode", {}).get("enum")
    if not isinstance(mode_enum, list) or not {"balanced", "unlimited"}.issubset(set(mode_enum)):
        raise ValueError("Continuum request schema does not define supported perseverance modes.")
    manifest_protocol = manifest.get("protocol")
    if not isinstance(manifest_protocol, dict) or manifest_protocol.get("path") != "protocol.json" or manifest_protocol.get("version") != protocol.get("version"):
        raise ValueError("Continuum manifest and protocol versions do not match.")
    try:
        compile((root / "bridge.py").read_text(encoding="utf-8"), str(root / "bridge.py"), "exec")
    except (OSError, SyntaxError) as exc:
        raise ValueError("Continuum bridge is not valid Python source.") from exc
    if manifest.get("integration_status") != "compatible" or manifest.get("native_training_verified") is not False:
        raise ValueError("Bundle must not claim unverified native status.")
    if manifest.get("engine_neutral") is not True or manifest.get("auto_execute") is not False:
        raise ValueError("Continuum bundle violates engine-neutral safety defaults.")
    hashes = manifest.get("files_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(names[1:]):
        raise ValueError("Continuum bundle integrity manifest is incomplete.")
    for name in names[1:]:
        if hashes[name] != _sha256(root / name):
            raise ValueError("Continuum bundle integrity check failed: " + name)
    return {"valid": True, "integration_status": "compatible", "native_training_verified": False,
            "engine_neutral": True, "auto_execute": False, "files": len(names),
            "protocol_version": protocol["version"], "request_schema": "request.schema.json"}


def create_continuum_bundle(model_path: str | Path, *, output_format: str,
                            source_model: str, model_name: str | None = None) -> dict[str, Any]:
    """Add a verified opt-in sidecar without changing model weights/config/tokenizer."""
    target = Path(model_path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError("Cannot integrate Continuum: exported model artifact is missing.")
    if output_format == "ternary":
        raise ValueError("Continuum requires a standard inference model; use Ternary + MLX or MLX export.")
    model_dir = target if target.is_dir() else None
    if model_dir:
        config = model_dir / "config.json"
        if not config.is_file():
            raise ValueError("Continuum integration requires an exported model config.json.")
        try:
            config_data = json.loads(config.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Exported config.json is not valid JSON.") from exc
        if not isinstance(config_data, dict):
            raise ValueError("Exported config.json must be a JSON object.")
        architecture = {key: config_data[key] for key in ("model_type", "architectures", "vocab_size", "hidden_size") if key in config_data}
        bundle = model_dir / "continuum"
    else:
        architecture = {}
        bundle = target.with_name(target.name + ".continuum")
    if bundle.exists():
        raise FileExistsError("Continuum bundle already exists; refusing to overwrite: " + str(bundle))
    protected = []
    if model_dir:
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            path = model_dir / name
            if path.is_file():
                protected.append((path, _sha256(path)))
    bundle.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".continuum-export-", dir=str(bundle.parent)))
    try:
        (temp / "protocol.json").write_text(json.dumps(PROTOCOL, indent=2) + "\n", encoding="utf-8")
        (temp / "request.schema.json").write_text(json.dumps(REQUEST_SCHEMA, indent=2) + "\n", encoding="utf-8")
        (temp / "bridge.py").write_text(BRIDGE, encoding="utf-8")
        (temp / "MODEL_CONTRACT.md").write_text(
            "# Continuum model contract\n\n"
            "This export is **Continuum-compatible**, not certified Continuum-native. Model weights are unchanged.\n\n"
            "## Activation\n\n"
            "A host opts in per request by sending POST /v1/chat/completions with the top-level perseverance object "
            "and mode balanced or unlimited. Omit perseverance for ordinary one-shot inference. Set stream=true for "
            "Server-Sent Events using standard OpenAI chat-completion data frames only. The response includes "
            "X-Continuum-Task-ID and X-Continuum-Events-URL headers. Token deltas are provisional; the companion "
            "GET /api/tasks/{task_id}/events endpoint carries progress and lifecycle events, including message.commit, "
            "task.completed, task.paused, task.failed, and stream.reset. Clients must treat task.completed as the final "
            "commit and discard provisional output after stream.reset or task.failed. Non-stream requests return HTTP 202 "
            "with task and event URLs. Reconnect to the events endpoint with Last-Event-ID to resume delivery. "
            "A Continuum-aware runtime removes perseverance before forwarding the regular messages to its model provider. "
            "See request.schema.json.\n\n"
            "## Host responsibilities\n\n"
            "The host owns task state, checkpoints, retries, persistence, tools, permissions, scheduling, and execution. "
            "It validates every model control request. A control envelope is never proof that an action occurred. "
            "No code in this bundle auto-runs, installs itself, patches an engine, modifies model configuration, "
            "or executes model-generated code.\n\n"
            "Load the model normally in MLX, Transformers, Ollama, llama.cpp, or another supported engine. "
            "Use the bridge only from an application that explicitly implements the Continuum request contract.\n\n"
            "Security note: manifest hashes detect accidental corruption but are not a cryptographic signature. "
            "Do not automatically execute or import bridge code from an untrusted model repository. Implement the "
            "protocol in the trusted host or verify package provenance under your own signing policy.\n",
            encoding="utf-8",
        )
        file_hashes = {name: _sha256(temp / name) for name in
                       ("protocol.json", "request.schema.json", "bridge.py", "MODEL_CONTRACT.md")}
        manifest = {
            "schema_version": SCHEMA_VERSION, "name": model_name or target.stem,
            "integration": "Continuum", "integration_status": "compatible",
            "native_training_verified": False, "engine_neutral": True, "auto_execute": False,
            "model_artifact_modified": False, "source_model": source_model,
            "model_format": output_format, "architecture": architecture,
            "protocol": {"path": "protocol.json", "version": PROTOCOL["version"]},
            "request_schema": "request.schema.json", "runtime_bridge": "bridge.py",
            "host_runtime": "Persistent or another Continuum-aware host",
            "files_sha256": file_hashes, "created_by": "Forge",
        }
        (temp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        verify_continuum_bundle(temp)
        os.replace(temp, bundle)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    for path, before in protected:
        if _sha256(path) != before:
            shutil.rmtree(bundle, ignore_errors=True)
            raise RuntimeError("Continuum export unexpectedly modified model compatibility file: " + path.name)
    result = verify_continuum_bundle(bundle)
    result.update({"bundle_path": str(bundle), "manifest_path": str(bundle / "manifest.json")})
    return result

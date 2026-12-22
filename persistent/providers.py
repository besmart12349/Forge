from __future__ import annotations

import http.client
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .config import default_home
from .multimodal import MediaStore, MultimodalInputError, materialize_messages

PROVIDER_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,63}$")
ENV_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,127}$")
ALLOWED_TYPES = {"ollama", "openai_compatible"}
ALLOWED_PROFILE_FIELDS = {
    "id", "name", "type", "base_url", "default_model", "api_key_env",
    "tool_mode", "enabled", "options",
}
ALLOWED_OPTIONS = {
    "temperature", "top_p", "top_k", "max_tokens", "context_length",
    "repetition_penalty", "keep_alive", "reasoning_effort",
}


class ProviderError(RuntimeError):
    """A provider failure. ``retryable=False`` marks configuration errors that no retry can fix."""

    def __init__(self, message: str, status: int | None = None, retryable: bool | None = None):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


def validate_profile(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Provider profile must be a JSON object.")
    unknown = set(raw) - ALLOWED_PROFILE_FIELDS
    if unknown:
        raise ValueError("Unknown provider fields: " + ", ".join(sorted(unknown)))
    profile = dict(raw)
    profile_id = profile.get("id")
    if not isinstance(profile_id, str) or not PROVIDER_ID_RE.fullmatch(profile_id):
        raise ValueError("Provider id must be 2–64 letters, numbers, dots, underscores, or hyphens.")
    name = profile.get("name", profile_id)
    provider_type = profile.get("type")
    if provider_type not in ALLOWED_TYPES:
        raise ValueError("Provider type must be ollama or openai_compatible.")
    base_url = profile.get("base_url")
    if not isinstance(base_url, str) or len(base_url) > 500:
        raise ValueError("Provider base_url is required.")
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Provider base_url must be a valid HTTP(S) URL without credentials, query, or fragment.")
    local_hosts = {"127.0.0.1", "localhost", "::1"}
    if parsed.scheme == "http" and parsed.hostname not in local_hosts:
        raise ValueError("Non-local provider endpoints must use HTTPS.")
    if provider_type == "ollama" and parsed.path not in {"", "/", "/api"}:
        raise ValueError("Ollama base_url should be the server root, without an API path.")
    if provider_type == "openai_compatible" and parsed.path not in {"", "/", "/v1"}:
        raise ValueError("OpenAI-compatible base_url should be the server root or end in /v1.")
    default_model = profile.get("default_model", "")
    if not isinstance(default_model, str) or len(default_model) > 240:
        raise ValueError("default_model must be a model identifier of at most 240 characters.")
    api_key_env = profile.get("api_key_env")
    if api_key_env is not None and (not isinstance(api_key_env, str) or not ENV_NAME_RE.fullmatch(api_key_env)):
        raise ValueError("api_key_env must be an environment variable name, not a secret value.")
    tool_mode = profile.get("tool_mode", "auto")
    if tool_mode not in {"auto", "native", "prompted"}:
        raise ValueError("tool_mode must be auto, native, or prompted.")
    enabled = profile.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be true or false.")
    options = profile.get("options", {})
    if not isinstance(options, dict) or set(options) - ALLOWED_OPTIONS:
        raise ValueError("options contains unsupported model parameters.")
    for key in ("temperature", "top_p", "repetition_penalty"):
        if key in options and (not isinstance(options[key], (int, float)) or isinstance(options[key], bool)):
            raise ValueError(f"options.{key} must be numeric.")
    if "top_k" in options and (type(options["top_k"]) is not int or options["top_k"] < 1):
        raise ValueError("options.top_k must be a positive integer.")
    if "max_tokens" in options and (type(options["max_tokens"]) is not int or not 1 <= options["max_tokens"] <= 65536):
        raise ValueError("options.max_tokens must be between 1 and 65536.")
    if "context_length" in options and (type(options["context_length"]) is not int or not 1024 <= options["context_length"] <= 1048576):
        raise ValueError("options.context_length must be between 1024 and 1048576.")
    if "keep_alive" in options and not isinstance(options["keep_alive"], (str, int)):
        raise ValueError("options.keep_alive must be a duration string or integer.")
    if "reasoning_effort" in options and options["reasoning_effort"] not in {"none", "minimal", "low", "medium", "high"}:
        raise ValueError("options.reasoning_effort must be none, minimal, low, medium, or high.")
    return {
        "id": profile_id,
        "name": str(name)[:100],
        "type": provider_type,
        "base_url": base_url.rstrip("/"),
        "default_model": default_model,
        "api_key_env": api_key_env,
        "tool_mode": tool_mode,
        "enabled": enabled,
        "options": options,
    }


class ProviderRegistry:
    """Provider profile store. API keys are referenced by environment variable only."""

    def __init__(self, path: Path | None = None):
        self.path = path or (default_home() / "providers.json")

    @staticmethod
    def default_profile() -> dict[str, Any]:
        return {
            "id": "ollama-local",
            "name": "Ollama (local)",
            "type": "ollama",
            "base_url": "http://127.0.0.1:11434",
            "default_model": "recursive-gemma4-e2b",
            "api_key_env": None,
            "tool_mode": "auto",
            "enabled": True,
            "options": {
                "temperature": 0.7,
                "top_p": 0.9,
                "max_tokens": 2048,
                "context_length": 32768,
            },
        }

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"default_provider": "ollama-local", "providers": [self.default_profile()]}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read provider profiles: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("providers"), list):
            raise ValueError("providers.json must contain a providers array.")
        profiles = [validate_profile(item) for item in data["providers"]]
        ids = [item["id"] for item in profiles]
        if len(ids) != len(set(ids)):
            raise ValueError("Provider ids must be unique.")
        default_provider = data.get("default_provider")
        if default_provider not in ids:
            raise ValueError("default_provider must reference an existing provider.")
        return {"default_provider": default_provider, "providers": profiles}

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(temp, 0o600)
            os.chmod(self.path.parent, 0o700)
        except OSError:
            pass
        temp.replace(self.path)

    def list(self) -> dict[str, Any]:
        data = self._read()
        return {
            "default_provider": data["default_provider"],
            "providers": [{**item, "api_key_configured": bool(item.get("api_key_env") and os.environ.get(item["api_key_env"]))} for item in data["providers"]],
        }

    def get(self, profile_id: str | None = None) -> dict[str, Any]:
        data = self._read()
        selected = profile_id or data["default_provider"]
        for profile in data["providers"]:
            if profile["id"] == selected:
                if not profile["enabled"]:
                    raise ProviderError(f"Provider '{selected}' is disabled.")
                return profile
        raise ProviderError(f"Provider '{selected}' is not configured.")

    def upsert(self, profile: dict[str, Any], make_default: bool = False) -> dict[str, Any]:
        normalized = validate_profile(profile)
        data = self._read()
        replaced = False
        output = []
        for existing in data["providers"]:
            if existing["id"] == normalized["id"]:
                output.append(normalized)
                replaced = True
            else:
                output.append(existing)
        if not replaced:
            output.append(normalized)
        data["providers"] = output
        if make_default or not data.get("default_provider"):
            data["default_provider"] = normalized["id"]
        self._write(data)
        return normalized

    def delete(self, profile_id: str) -> bool:
        data = self._read()
        if profile_id == data["default_provider"]:
            raise ValueError("Select another default provider before deleting this profile.")
        updated = [item for item in data["providers"] if item["id"] != profile_id]
        if len(updated) == len(data["providers"]):
            return False
        if not updated:
            raise ValueError("At least one provider profile must remain.")
        data["providers"] = updated
        self._write(data)
        return True

    def set_default(self, profile_id: str) -> None:
        data = self._read()
        if not any(item["id"] == profile_id for item in data["providers"]):
            raise ValueError("Provider profile was not found.")
        data["default_provider"] = profile_id
        self._write(data)

    def client(self, profile_id: str | None = None):
        return ProviderClient(self.get(profile_id))


class ProviderClient:
    def __init__(self, profile: dict[str, Any], media_store: MediaStore | None = None):
        self.profile = profile
        self.media_store = media_store
        self.provider_type = profile["type"]
        self.base_url = profile["base_url"]
        self.options = profile.get("options", {})
        self.model = profile["default_model"]
        env_name = profile.get("api_key_env")
        self.api_key = os.environ.get(env_name) if env_name else None
        if env_name and not self.api_key:
            raise ProviderError(
                f"Set the {env_name} environment variable to use provider '{profile['id']}'.",
                retryable=False,
            )

    @staticmethod
    def _ollama_image_payload(url: str) -> str:
        match = re.fullmatch(
            r"data:(image/(?:jpeg|png|webp|gif));base64,(.*)",
            str(url or ""),
            flags=re.DOTALL,
        )
        if not match:
            raise ProviderError("Ollama image input requires a supported base64 image data URL.")
        try:
            import base64
            base64.b64decode(match.group(2), validate=True)
        except (ValueError, TypeError) as exc:
            raise ProviderError("Ollama image input contains invalid base64 data.") from exc
        return match.group(2)

    @staticmethod
    def _normalize_ollama_messages(messages: list[dict]) -> list[dict]:
        """Map text/image content blocks to Ollama's native chat message format.

        Timestamped video frames are transported as ordered images with their
        timestamps in adjacent text blocks. Audio uses Ollama's OpenAI-compatible
        endpoint instead of this native API path.
        """
        system_parts: list[str] = []
        conversation: list[dict] = []
        for item in messages:
            message = dict(item)
            role = message.get("role")
            content = message.get("content", "")
            images: list[str] = []
            if isinstance(content, list):
                text_parts: list[str] = []
                for block in content:
                    if not isinstance(block, dict):
                        raise ProviderError("Multimodal content blocks must be objects.")
                    block_type = block.get("type")
                    if block_type == "text" and isinstance(block.get("text"), str):
                        text_parts.append(block["text"])
                    elif block_type == "image_url":
                        image = block.get("image_url") or {}
                        url = image.get("url") if isinstance(image, dict) else None
                        images.append(ProviderClient._ollama_image_payload(url))
                    elif block_type == "input_audio":
                        raise ProviderError(
                            "Ollama audio input must use the OpenAI-compatible /v1/chat/completions path."
                        )
                    else:
                        raise ProviderError("Unsupported multimodal block for the Ollama provider: " + str(block_type))
                content = "\n".join(text_parts)
            if role in {"system", "developer"}:
                if isinstance(content, str) and content:
                    label = "System instructions" if role == "system" else "Developer instructions"
                    system_parts.append(f"[{label}]\n{content}")
                if images:
                    raise ProviderError("System and developer messages cannot contain images.")
            else:
                message["content"] = content if isinstance(content, str) else ""
                if images:
                    message["images"] = images
                conversation.append(message)
        if system_parts:
            return [{"role": "system", "content": "\n\n".join(system_parts)}, *conversation]
        return conversation

    @staticmethod
    def _contains_audio(messages: list[dict]) -> bool:
        return any(
            isinstance(message.get("content"), list)
            and any(
                isinstance(block, dict) and (
                    block.get("type") == "input_audio"
                    or (block.get("type") == "continuum_media_ref" and block.get("kind") == "audio")
                )
                for block in message["content"]
            )
            for message in messages
        )

    @staticmethod
    def _normalize_ollama_openai_messages(messages: list[dict]) -> list[dict]:
        """Normalize roles while preserving OpenAI-style multimodal content parts."""
        system_parts: list[str] = []
        conversation: list[dict] = []
        for item in messages:
            message = dict(item)
            role = message.get("role")
            if role in {"system", "developer"}:
                content = message.get("content", "")
                if not isinstance(content, str):
                    raise ProviderError("Ollama system and developer instructions must be text-only.")
                if content:
                    label = "System instructions" if role == "system" else "Developer instructions"
                    system_parts.append(f"[{label}]\\n{content}")
            else:
                conversation.append(message)
        if system_parts:
            return [{"role": "system", "content": "\\n\\n".join(system_parts)}, *conversation]
        return conversation

    def _prepare_messages(self, messages: list[dict]) -> list[dict]:
        try:
            hydrated = materialize_messages(messages, self.media_store)
        except MultimodalInputError as exc:
            raise ProviderError("Could not load a durable Continuum media attachment: " + str(exc)) from exc
        if self.provider_type != "ollama":
            return hydrated
        if self._contains_audio(hydrated):
            return self._normalize_ollama_openai_messages(hydrated)
        return self._normalize_ollama_messages(hydrated)

    def _openai_url(self, suffix: str) -> str:
        if self.provider_type != "ollama":
            return self._url(suffix)
        base = self.base_url.rstrip("/")
        if base.endswith("/api"):
            base = base[:-4]
        if base.endswith("/v1"):
            base = base[:-3]
        return base + "/v1" + suffix

    def _url(self, suffix: str) -> str:
        if self.provider_type == "ollama":
            return self.base_url + ("/api" if not self.base_url.endswith("/api") else "") + suffix
        base = self.base_url if self.base_url.endswith("/v1") else self.base_url + "/v1"
        return base + suffix

    def _request(self, method: str, url: str, payload: dict | None = None, timeout: int = 180) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                parsed = json.loads(response.read().decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ProviderError("Provider returned a non-object JSON response.")
                return parsed
        except urllib.error.HTTPError as exc:
            body = exc.read(2000).decode("utf-8", errors="replace")
            raise ProviderError(f"HTTP {exc.code} from {url}: {body[:500]}", exc.code) from exc
        except (OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeDecodeError) as exc:
            # OSError covers URLError, timeouts, and connection resets; HTTPException
            # covers truncated responses. All of them are transport failures.
            raise ProviderError(f"Could not reach provider {self.profile['id']}: {exc}") from exc

    def list_models(self) -> list[str]:
        if self.provider_type == "ollama":
            payload = self._request("GET", self._url("/tags"), timeout=20)
            return sorted(item["name"] for item in payload.get("models", []) if isinstance(item, dict) and isinstance(item.get("name"), str))
        payload = self._request("GET", self._url("/models"), timeout=20)
        return sorted(item["id"] for item in payload.get("data", []) if isinstance(item, dict) and isinstance(item.get("id"), str))

    def chat(self, model: str, messages: list[dict], tools: list[dict] | None, timeout: int = 180, force_prompted: bool = False, json_mode: bool = False) -> dict:
        tool_mode = self.profile.get("tool_mode", "auto")
        use_native = bool(tools) and tool_mode != "prompted" and not force_prompted
        request_messages = self._prepare_messages(messages)
        if tools and not use_native:
            action_instructions = (
                "AVAILABLE ACTIONS (only use when needed):\n"
                + json.dumps(tools, ensure_ascii=False)
                + "\nTo request one action, output exactly this envelope and no other text:\n"
                + '<persistent_action>{"name":"registered_tool_name","arguments":{}}</persistent_action>\n'
                + "Do not output an action envelope unless the latest user explicitly authorized that action. "
                + "Never invent tool names or arguments."
            )
            if request_messages and request_messages[0].get("role") == "system":
                request_messages[0]["content"] += "\n\n" + action_instructions
            else:
                request_messages.insert(0, {"role": "system", "content": action_instructions})
        use_ollama_audio_api = self.provider_type == "ollama" and self._contains_audio(messages)
        if self.provider_type == "ollama" and not use_ollama_audio_api:
            payload = {
                "model": model,
                "messages": request_messages,
                "stream": False,
                "options": {
                    "temperature": min(max(float(self.options.get("temperature", 0.7)), 0.0), 0.2) if json_mode else self.options.get("temperature", 0.7),
                    "top_p": self.options.get("top_p", 0.9),
                    "top_k": self.options.get("top_k", 40),
                    "num_predict": self.options.get("max_tokens", 2048),
                    "num_ctx": self.options.get("context_length", 32768),
                    "repeat_penalty": self.options.get("repetition_penalty", 1.0),
                },
            }
            if self.options.get("keep_alive") is not None:
                payload["keep_alive"] = self.options["keep_alive"]
            if self.options.get("reasoning_effort") is not None:
                payload["think"] = self.options["reasoning_effort"]
            if use_native:
                payload["tools"] = tools
            if json_mode:
                payload["format"] = "json"
            try:
                data = self._request("POST", self._url("/chat"), payload, timeout)
            except ProviderError as exc:
                if json_mode and exc.status in {400, 404, 422}:
                    payload.pop("format", None)
                    data = self._request("POST", self._url("/chat"), payload, timeout)
                elif use_native and tool_mode == "auto" and exc.status in {400, 404, 422}:
                    return self.chat(model, messages, tools, timeout=timeout, force_prompted=True, json_mode=json_mode)
                else:
                    raise
            raw = data.get("message") or {}
        else:
            payload = {
                "model": model,
                "messages": request_messages,
                "stream": False,
                "temperature": min(max(float(self.options.get("temperature", 0.7)), 0.0), 0.2) if json_mode else self.options.get("temperature", 0.7),
                "top_p": self.options.get("top_p", 0.9),
                "max_tokens": self.options.get("max_tokens", 2048),
            }
            if self.options.get("repetition_penalty", 1.0) != 1.0:
                payload["repetition_penalty"] = self.options["repetition_penalty"]
            if self.options.get("reasoning_effort") is not None:
                payload["reasoning_effort"] = self.options["reasoning_effort"]
            if use_native:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                data = self._request("POST", self._openai_url("/chat/completions"), payload, timeout)
            except ProviderError as exc:
                if json_mode and exc.status in {400, 404, 422}:
                    payload.pop("response_format", None)
                    data = self._request("POST", self._openai_url("/chat/completions"), payload, timeout)
                elif use_native and tool_mode == "auto" and exc.status in {400, 404, 422}:
                    return self.chat(model, messages, tools, timeout=timeout, force_prompted=True, json_mode=json_mode)
                else:
                    raise
            try:
                raw = data["choices"][0]["message"]
            except (KeyError, IndexError, TypeError) as exc:
                raise ProviderError("Provider returned no chat message.") from exc
        if not isinstance(raw, dict):
            raise ProviderError("Provider returned an invalid assistant message.")
        calls = []
        for call in raw.get("tool_calls") or []:
            function = call.get("function", {}) if isinstance(call, dict) else {}
            if not isinstance(function, dict):
                continue
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            if isinstance(arguments, dict):
                calls.append({
                    "id": str(call.get("id") or ""),
                    "name": function.get("name", ""),
                    "arguments": arguments,
                    "raw": call,
                })
        return {
            "content": str(raw.get("content") or ""),
            "tool_calls": calls,
            "raw_message": raw,
            "native_tools": use_native,
            "provider": self.profile["id"],
            "model": model,
        }

    def stream_chat(self, model: str, messages: list[dict], timeout: int = 180,
                    json_mode: bool = False, on_delta=None) -> dict:
        """Stream text from Ollama NDJSON or OpenAI-compatible SSE.

        The callback receives content deltas only. The complete response is still
        returned so callers can validate structured control envelopes before
        committing any state transition.
        """
        use_ollama_audio_api = self.provider_type == "ollama" and self._contains_audio(messages)
        request_messages = self._prepare_messages(messages)
        temperature = self.options.get("temperature", 0.7)
        if json_mode:
            temperature = min(max(float(temperature), 0.0), 0.2)
        if self.provider_type == "ollama" and not use_ollama_audio_api:
            payload = {
                "model": model, "messages": request_messages, "stream": True,
                "options": {
                    "temperature": temperature,
                    "top_p": self.options.get("top_p", 0.9),
                    "top_k": self.options.get("top_k", 40),
                    "num_predict": self.options.get("max_tokens", 2048),
                    "num_ctx": self.options.get("context_length", 32768),
                    "repeat_penalty": self.options.get("repetition_penalty", 1.0),
                },
            }
            if self.options.get("keep_alive") is not None:
                payload["keep_alive"] = self.options["keep_alive"]
            if self.options.get("reasoning_effort") is not None:
                payload["think"] = self.options["reasoning_effort"]
            if json_mode:
                payload["format"] = "json"
            url = self._url("/chat")
        else:
            payload = {
                "model": model, "messages": request_messages, "stream": True,
                "temperature": temperature, "top_p": self.options.get("top_p", 0.9),
                "max_tokens": self.options.get("max_tokens", 2048),
            }
            if self.options.get("repetition_penalty", 1.0) != 1.0:
                payload["repetition_penalty"] = self.options["repetition_penalty"]
            if self.options.get("reasoning_effort") is not None:
                payload["reasoning_effort"] = self.options["reasoning_effort"]
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            url = self._openai_url("/chat/completions")

        headers = {"Content-Type": "application/json",
                   "Accept": "application/x-ndjson, text/event-stream"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key

        def open_stream(body):
            request = urllib.request.Request(
                url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST",
            )
            try:
                return urllib.request.urlopen(request, timeout=timeout)
            except urllib.error.HTTPError as exc:
                message = exc.read(2000).decode("utf-8", errors="replace")
                raise ProviderError(f"HTTP {exc.code} from {url}: {message[:500]}", exc.code) from exc
            except (OSError, http.client.HTTPException) as exc:
                raise ProviderError(f"Could not reach provider {self.profile['id']}: {exc}") from exc

        delivered = False
        attempts = 0
        while True:
            attempts += 1
            complete = []
            tool_calls = {}
            terminal_seen = False
            try:
                response = open_stream(payload)
                with response:
                    if self.provider_type == "ollama" and not use_ollama_audio_api:
                        for raw_line in response:
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if not line:
                                continue
                            try:
                                item = json.loads(line)
                            except json.JSONDecodeError as exc:
                                raise ProviderError("Ollama returned malformed streaming JSON.") from exc
                            if item.get("error"):
                                raise ProviderError(str(item["error"])[:500])
                            terminal_seen = terminal_seen or item.get("done") is True
                            message = item.get("message") or {}
                            delta = message.get("content", "") if isinstance(message, dict) else ""
                            if isinstance(delta, str) and delta:
                                complete.append(delta)
                                delivered = True
                                if on_delta:
                                    on_delta(delta)
                            for call in (message.get("tool_calls") or []) if isinstance(message, dict) else []:
                                if isinstance(call, dict):
                                    tool_calls[len(tool_calls)] = call
                    else:
                        for raw_line in response:
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if not line or line.startswith(":") or not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                terminal_seen = True
                                break
                            try:
                                item = json.loads(data)
                            except json.JSONDecodeError as exc:
                                raise ProviderError("OpenAI-compatible provider returned malformed SSE JSON.") from exc
                            if item.get("error"):
                                error = item["error"]
                                message = error.get("message", str(error)) if isinstance(error, dict) else str(error)
                                raise ProviderError(str(message)[:500])
                            choices = item.get("choices") or []
                            if not choices:
                                continue
                            terminal_seen = terminal_seen or choices[0].get("finish_reason") is not None
                            delta_obj = choices[0].get("delta") or {}
                            delta = delta_obj.get("content", "")
                            if isinstance(delta, str) and delta:
                                complete.append(delta)
                                delivered = True
                                if on_delta:
                                    on_delta(delta)
                            for call in delta_obj.get("tool_calls") or []:
                                if isinstance(call, dict):
                                    index = call.get("index", len(tool_calls))
                                    current = tool_calls.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                                    if call.get("id"):
                                        current["id"] = call["id"]
                                    function = call.get("function") or {}
                                    if function.get("name"):
                                        current["function"]["name"] += function["name"]
                                    if function.get("arguments"):
                                        current["function"]["arguments"] += function["arguments"]
                if not terminal_seen:
                    raise ProviderError("Provider stream ended without a terminal completion marker.")
                return {"content": "".join(complete),
                        "tool_calls": list(tool_calls.values()),
                        "provider": self.profile["id"], "model": model}
            except (OSError, http.client.HTTPException) as exc:
                raise ProviderError(f"Provider stream was interrupted: {exc}") from exc
            except ProviderError as exc:
                if json_mode and not delivered and attempts == 1 and exc.status in {400, 404, 422}:
                    payload.pop("format" if self.provider_type == "ollama" and not use_ollama_audio_api else "response_format", None)
                    continue
                raise

    def assistant_history_message(self, response: dict) -> dict:
        raw = dict(response["raw_message"])
        raw.setdefault("role", "assistant")
        return raw

    def tool_result_message(self, call: dict, name: str, result: dict) -> dict:
        content = json.dumps(result, ensure_ascii=False)
        if self.provider_type == "ollama":
            return {"role": "tool", "tool_name": name, "content": content}
        return {"role": "tool", "tool_call_id": call.get("id", ""), "content": content}


def parse_prompted_action(content: str) -> dict | None:
    match = re.search(r"<persistent_action>\s*(\{.*?\})\s*</persistent_action>", content or "", re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("name"), str) or not isinstance(payload.get("arguments", {}), dict):
        return None
    return {"id": "prompted-" + payload["name"], "name": payload["name"], "arguments": payload.get("arguments", {}), "raw": payload}

"""Inference engines Forge can chat and evaluate with.

Engines
  mlx                 Apple silicon, in-process via mlx-lm (run in a worker process).
  transformers        Hugging Face Transformers + PyTorch: CUDA, Apple MPS, or CPU (worker process).
  ollama              A running Ollama server (default http://127.0.0.1:11434).
  openai_compatible   Any OpenAI-style /v1/chat/completions server: OpenAI, vLLM, llama.cpp, LM Studio.

Remote engines retry transient failures (429 and 5xx, connection resets) with backoff and turn
HTTP errors into messages that name the endpoint and status. Secrets are passed per request and
are never written to disk.
"""
from __future__ import annotations

import importlib.util
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any
from reasoning import format_chat_prompt

ENGINES = ("mlx", "transformers", "ollama", "openai_compatible")
REMOTE_ENGINES = ("ollama", "openai_compatible")
RETRY_STATUSES = {429, 500, 502, 503, 504}
DEFAULT_OLLAMA = "http://127.0.0.1:11434"


class EngineError(RuntimeError):
    """A request to an engine failed in a way the user can act on."""


THINK_RE = re.compile(r"<(?:think|thinking)>(.*?)</(?:think|thinking)>", re.DOTALL)
END_MARKERS = ("<|im_end|>", "<|endoftext|>", "<|end_of_turn|>", "<|eot_id|>", "</s>")


def split_thinking(text: str) -> tuple[str, str]:
    """Split a model response into (thinking, answer).

    Reasoning models put their chain of thought in a <think>...</think> block
    (some datasets use <thinking>...</thinking>) and the answer after it. An
    unclosed block means the model is still thinking, so the whole tail is
    thinking and the answer is empty. Text before the block is kept with the answer.
    """
    if not isinstance(text, str) or "<think" not in text:
        return "", text or ""
    match = THINK_RE.search(text)
    if match:
        thinking = match.group(1).strip()
        answer = (text[: match.start()] + text[match.end():]).strip()
        # Removing a mid-sentence block leaves a double space at the seam.
        answer = re.sub(r"[ \t]+", " ", answer)
        return thinking, answer
    for open_tag in ("<think>", "<thinking>"):
        if open_tag in text:
            before, rest = text.split(open_tag, 1)
            thinking = rest.strip()
            return (thinking, before.strip()) if before.strip() else (thinking, "")
    return "", text


def strip_end_markers(text: str) -> str:
    """Remove chat-template end-of-turn markers, leaving <think> tags intact."""
    for marker in END_MARKERS:
        text = text.replace(marker, "")
    return text


def validate_endpoint(url: str | None) -> str:
    parsed = urllib.parse.urlparse(url or "")
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("Endpoint must be a valid HTTP or HTTPS URL without a username or password in it.")
    return url.rstrip("/")


def _request(method: str, url: str, payload: dict[str, Any] | None, headers: dict[str, str], timeout: float, retries: int = 2) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    base_headers = {"Accept": "application/json"}
    if payload is not None:
        base_headers["Content-Type"] = "application/json"
    last: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={**base_headers, **headers}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read(2000).decode("utf-8", errors="replace")
            if exc.code in RETRY_STATUSES and attempt < retries:
                last = exc
                time.sleep(min(8, 2 ** attempt))
                continue
            hint = " Check the API key." if exc.code in {401, 403} else ""
            raise EngineError("HTTP " + str(exc.code) + " from " + url + "." + hint + " " + body[:400]) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
            if attempt < retries:
                time.sleep(min(8, 2 ** attempt))
                continue
            raise EngineError("Could not reach " + url + ": " + str(exc)) from exc
        except json.JSONDecodeError as exc:
            raise EngineError("The server at " + url + " did not return JSON.") from exc
    raise EngineError("Request to " + url + " failed: " + str(last))


def _auth(api_key: str | None) -> dict[str, str]:
    return {"Authorization": "Bearer " + api_key} if api_key else {}


def openai_stream_delta(line: str) -> str | None:
    """Extract one text delta from an OpenAI-style SSE line, or None.

    Returns "" for a keep-alive / empty line and None for the [DONE] marker,
    so callers can tell "no text yet" apart from "stream finished".
    """
    line = line.strip()
    if not line.startswith("data:"):
        return ""
    data = line[5:].strip()
    if data == "[DONE]":
        return None
    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return ""
    try:
        return str(payload["choices"][0]["delta"].get("content") or "")
    except (KeyError, IndexError, TypeError):
        return ""


def ollama_stream_delta(line: str) -> str:
    """Extract one text delta from an Ollama streaming JSON line."""
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        return ""
    try:
        return str(payload["message"].get("content") or "")
    except (KeyError, TypeError):
        return ""


def vision_user_content(text: str, image: str | None) -> Any:
    """User content for an OpenAI-style chat call, with an image block if given.

    The image is a URL or a data URL (data:image/...;base64,...). Without
    an image this returns the plain text, so text-only calls are unchanged.
    """
    if not image:
        return text
    return [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": image}}]


def ollama_image_b64(image: str | None) -> list[str]:
    """Base64 payloads for Ollama's images field (data-URL prefix stripped)."""
    if not image:
        return []
    if image.startswith("data:") and "," in image:
        return [image.split(",", 1)[1]]
    if image.startswith("http://") or image.startswith("https://"):
        return []
    return [image]


class OpenAICompatible:
    name = "openai_compatible"

    def __init__(self, endpoint: str, model: str, api_key: str | None = None, timeout: float = 600):
        base = validate_endpoint(endpoint)
        self.base = base if base.endswith("/v1") else base + "/v1"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def list_models(self) -> list[str]:
        data = _request("GET", self.base + "/models", None, _auth(self.api_key), 15)
        return sorted(str(item["id"]) for item in data.get("data", []) if isinstance(item, dict) and "id" in item)

    def generate(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float, top_p: float, repetition_penalty: float = 1.0, image: str | None = None, reasoning_effort: str = "auto") -> str:
        payload: dict[str, Any] = {"model": self.model, "messages": self._with_image(messages, image), "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p, "stream": False}
        if repetition_penalty != 1.0:
            payload["repetition_penalty"] = repetition_penalty
        if reasoning_effort != "auto":
            payload["reasoning_effort"] = "high" if reasoning_effort == "ultra" else reasoning_effort
        data = _request("POST", self.base + "/chat/completions", payload, _auth(self.api_key), self.timeout)
        try:
            message = data["choices"][0]["message"]
            content = str(message.get("content") or "")
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if isinstance(reasoning, str) and reasoning.strip():
                return "<think>" + reasoning.strip() + "</think>" + ("\n" + content if content else "")
            return content
        except (KeyError, IndexError, TypeError) as exc:
            raise EngineError("The endpoint returned a response without a chat message.") from exc

    @staticmethod
    def _with_image(messages: list[dict[str, str]], image: str | None) -> list[dict[str, Any]]:
        if not image:
            return messages
        copied = [dict(m) for m in messages]
        for m in reversed(copied):
            if m.get("role") == "user":
                m["content"] = vision_user_content(str(m.get("content", "")), image)
                break
        return copied

    def generate_stream(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float, top_p: float, repetition_penalty: float = 1.0, image: str | None = None, reasoning_effort: str = "auto"):
        """Yield text and reasoning deltas from the endpoint's native SSE stream."""
        payload: dict[str, Any] = {"model": self.model, "messages": self._with_image(messages, image), "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p, "stream": True}
        if repetition_penalty != 1.0:
            payload["repetition_penalty"] = repetition_penalty
        if reasoning_effort != "auto":
            payload["reasoning_effort"] = "high" if reasoning_effort == "ultra" else reasoning_effort
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Accept": "text/event-stream", "Content-Type": "application/json", **_auth(self.api_key)}, method="POST")
        try:
            response = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            raise EngineError("HTTP " + str(exc.code) + " from " + self.base + "/chat/completions.") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise EngineError("Could not reach " + self.base + ": " + str(exc)) from exc
        with response:
            try:
                reasoning_open = False
                for raw in response:
                    line = raw.decode("utf-8", errors="replace")
                    if line.strip().startswith("data:") and '"error"' in line:
                        raise EngineError("The endpoint reported an error mid-stream: " + line.strip()[5:300])
                    if not line.strip().startswith("data:"):
                        continue
                    data = line.strip()[5:].strip()
                    if data == "[DONE]":
                        if reasoning_open:
                            yield "</think>"
                            reasoning_open = False
                        break
                    try:
                        delta_obj = json.loads(data)["choices"][0]["delta"]
                    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                        continue
                    reasoning = delta_obj.get("reasoning_content") or delta_obj.get("reasoning")
                    content = delta_obj.get("content")
                    if isinstance(reasoning, str) and reasoning:
                        if not reasoning_open:
                            yield "<think>"
                            reasoning_open = True
                        yield reasoning
                    if isinstance(content, str) and content:
                        if reasoning_open:
                            yield "</think>"
                            reasoning_open = False
                        yield content
                if reasoning_open:
                    yield "</think>"
            except (OSError, TimeoutError) as exc:
                raise EngineError("The stream from " + self.base + " was interrupted: " + str(exc)) from exc


class Ollama:
    name = "ollama"

    def __init__(self, endpoint: str | None, model: str, timeout: float = 600):
        self.base = validate_endpoint(endpoint or DEFAULT_OLLAMA)
        self.model = model
        self.timeout = timeout

    def list_models(self) -> list[str]:
        data = _request("GET", self.base + "/api/tags", None, {}, 15)
        return sorted(str(item["name"]) for item in data.get("models", []) if isinstance(item, dict) and "name" in item)

    def generate(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float, top_p: float, repetition_penalty: float = 1.0, image: str | None = None, reasoning_effort: str = "auto") -> str:
        payload = {
            "model": self.model,
            "messages": self._with_image(messages, image),
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": temperature, "top_p": top_p, "repeat_penalty": repetition_penalty},
        }
        data = _request("POST", self.base + "/api/chat", payload, {}, self.timeout)
        try:
            return str(data["message"]["content"] or "")
        except (KeyError, TypeError) as exc:
            raise EngineError("Ollama returned a response without a chat message.") from exc

    @staticmethod
    def _with_image(messages: list[dict[str, str]], image: str | None) -> list[dict[str, Any]]:
        if not image:
            return messages
        b64 = ollama_image_b64(image)
        if not b64:
            raise ValueError("Ollama needs an uploaded image file, not a URL, for vision chat.")
        copied = [dict(m) for m in messages]
        for m in reversed(copied):
            if m.get("role") == "user":
                m["images"] = b64
                break
        return copied

    def generate_stream(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float, top_p: float, repetition_penalty: float = 1.0, image: str | None = None, reasoning_effort: str = "auto"):
        """Yield text deltas from Ollama's newline-delimited JSON stream.

        No universal effort field is sent to Ollama; model defaults remain in effect.
        """
        payload = {
            "model": self.model,
            "messages": self._with_image(messages, image),
            "stream": True,
            "options": {"num_predict": max_tokens, "temperature": temperature, "top_p": top_p, "repeat_penalty": repetition_penalty},
        }
        req = urllib.request.Request(self.base + "/api/chat", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            response = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            raise EngineError("HTTP " + str(exc.code) + " from " + self.base + "/api/chat.") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise EngineError("Could not reach " + self.base + ": " + str(exc)) from exc
        with response:
            try:
                for raw in response:
                    line = raw.decode("utf-8", errors="replace")
                    if '"error"' in line:
                        try:
                            message = json.loads(line).get("error")
                        except (json.JSONDecodeError, AttributeError):
                            message = None
                        if message:
                            raise EngineError("Ollama reported an error: " + str(message)[:300])
                    delta = ollama_stream_delta(line)
                    if delta:
                        yield delta
            except (OSError, TimeoutError) as exc:
                raise EngineError("The stream from " + self.base + " was interrupted: " + str(exc)) from exc


def remote_engine(runtime: str, endpoint: str | None, model: str, api_key: str | None = None) -> OpenAICompatible | Ollama:
    if runtime == "ollama":
        return Ollama(endpoint, model)
    if runtime == "openai_compatible":
        if not endpoint:
            raise ValueError("Add an endpoint URL in connection settings first.")
        return OpenAICompatible(endpoint, model, api_key)
    raise ValueError("Not a remote engine: " + runtime)


def test_connection(runtime: str, endpoint: str | None, model: str | None, api_key: str | None, check_reply: bool = True) -> dict[str, Any]:
    """Verify a cloud or local-server connection: list models, then optionally send a tiny chat request."""
    engine = remote_engine(runtime, endpoint, model or "", api_key)
    started = time.monotonic()
    models = engine.list_models()
    listed = None
    if model:
        # Ollama reports untagged names with ":latest" appended, so accept either spelling.
        listed = any(name == model or name == model + ":latest" for name in models)
    result: dict[str, Any] = {"ok": True, "engine": runtime, "endpoint": engine.base, "models": models[:200], "model_count": len(models), "model_listed": listed}
    if check_reply and model:
        reply_started = time.monotonic()
        answer = engine.generate([{"role": "user", "content": "Reply with the single word OK."}], max_tokens=8, temperature=0.0, top_p=1.0)
        result["reply"] = answer.strip()[:120]
        result["reply_ms"] = round((time.monotonic() - reply_started) * 1000)
    result["total_ms"] = round((time.monotonic() - started) * 1000)
    return result


# ---- Local engines that run in this process -------------------------------

def transformers_status() -> tuple[bool, str]:
    missing = [name for name in ("torch", "transformers") if importlib.util.find_spec(name) is None]
    if missing:
        return False, "Install " + " and ".join(missing) + " to use the Transformers engine."
    return True, "Transformers engine is installed."


def has_peft_weights(adapter_path: str) -> bool:
    """True for a PEFT adapter folder. MLX adapters use adapters.safetensors and do not load here."""
    import os
    return any(os.path.isfile(os.path.join(adapter_path, name)) for name in ("adapter_model.safetensors", "adapter_model.bin"))


_LOAD_LOCK = threading.Lock()
_LOADED: dict[str, Any] = {"key": None, "model": None, "tokenizer": None, "device": None}


def load_transformers(model_id: str, adapter_path: str | None = None):
    """Load a causal LM once and reuse it while the same model and adapter are requested."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    key = model_id + "|" + (adapter_path or "")
    with _LOAD_LOCK:
        if _LOADED["key"] == key:
            return _LOADED["model"], _LOADED["tokenizer"], _LOADED["device"]
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        dtype = torch.float32 if device == "cpu" else torch.float16
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
        if adapter_path:
            # Only PEFT-format adapters (adapter_config.json) load here. MLX adapters use a different format.
            if not has_peft_weights(adapter_path):
                raise ValueError("This adapter was trained with MLX. Use the MLX engine, or train with the SSH CUDA target to get a PEFT adapter.")
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path).to(device)
        model.eval()
        _LOADED.update(key=key, model=model, tokenizer=tokenizer, device=device)
        return model, tokenizer, device


def transformers_generate(model_id: str, adapter_path: str | None, messages: list[dict[str, str]], *, max_tokens: int, temperature: float, top_p: float, repetition_penalty: float = 1.0, reasoning_effort: str = "auto") -> str:
    import torch

    model, tokenizer, device = load_transformers(model_id, adapter_path)
    prompt, _reasoning_control = format_chat_prompt(tokenizer, messages, reasoning_effort)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    kwargs: dict[str, Any] = {"max_new_tokens": max_tokens, "repetition_penalty": repetition_penalty, "pad_token_id": tokenizer.eos_token_id or tokenizer.pad_token_id}
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kwargs["do_sample"] = False
    with torch.no_grad():
        output = model.generate(**inputs, **kwargs)
    # skip_special_tokens=False keeps <think> tags (special tokens in reasoning
    # tokenizers) so the answer and thinking split the same way as in streaming.
    text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    return strip_end_markers(text).strip()


def load_image_pil(image: str):
    """Open a chat image from a data URL, an http(s) URL, or a local path."""
    import base64
    import io as _io
    from PIL import Image

    if image.startswith("data:") and "," in image:
        return Image.open(_io.BytesIO(base64.b64decode(image.split(",", 1)[1]))).convert("RGB")
    if image.startswith("http://") or image.startswith("https://"):
        with urllib.request.urlopen(image, timeout=30) as response:
            return Image.open(_io.BytesIO(response.read(20 * 1024 * 1024 + 1))).convert("RGB")
    return Image.open(image).convert("RGB")


_VLOADED: dict[str, Any] = {"key": None, "model": None, "processor": None, "device": None}


def load_vision_transformers(model_id: str, adapter_path: str | None = None):
    """Load a Transformers vision-language model once, reusing it like the text loader."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    key = model_id + "|" + (adapter_path or "")
    with _LOAD_LOCK:
        if _VLOADED["key"] == key:
            return _VLOADED["model"], _VLOADED["processor"], _VLOADED["device"]
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        dtype = torch.float32 if device == "cpu" else torch.float16
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype, device_map="auto" if device == "cuda" else None)
        if device != "cuda":
            model = model.to(device)
        if adapter_path:
            if not has_peft_weights(adapter_path):
                raise ValueError("This adapter was trained with MLX. Use the MLX engine, or train with the SSH CUDA target to get a PEFT adapter.")
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path).to(device)
        model.eval()
        _VLOADED.update(key=key, model=model, processor=processor, device=device)
        return model, processor, device


def _vision_prompt(processor: Any, messages: list[dict[str, str]], reasoning_effort: str = "auto") -> str:
    prompt, _reasoning_control = format_chat_prompt(processor, messages, reasoning_effort)
    return prompt


def transformers_vision_generate(model_id: str, adapter_path: str | None, messages: list[dict[str, str]], image: str, *, max_tokens: int, temperature: float, top_p: float, repetition_penalty: float = 1.0, reasoning_effort: str = "auto") -> str:
    import torch

    model, processor, device = load_vision_transformers(model_id, adapter_path)
    prompt = _vision_prompt(processor, messages, reasoning_effort)
    pil = load_image_pil(image)
    inputs = processor(text=prompt, images=pil, return_tensors="pt").to(device)
    kwargs: dict[str, Any] = {"max_new_tokens": max_tokens, "repetition_penalty": repetition_penalty}
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kwargs["do_sample"] = False
    with torch.no_grad():
        output = model.generate(**inputs, **kwargs)
    decoded = processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=False)[0]
    return strip_end_markers(decoded)


def transformers_vision_generate_stream(model_id: str, adapter_path: str | None, messages: list[dict[str, str]], image: str, *, max_tokens: int, temperature: float, top_p: float, repetition_penalty: float = 1.0, reasoning_effort: str = "auto"):
    from transformers import TextIteratorStreamer

    model, processor, device = load_vision_transformers(model_id, adapter_path)
    prompt = _vision_prompt(processor, messages, reasoning_effort)
    pil = load_image_pil(image)
    inputs = processor(text=prompt, images=pil, return_tensors="pt").to(device)
    streamer = TextIteratorStreamer(processor, skip_prompt=True, skip_special_tokens=False)
    kwargs: dict[str, Any] = {"max_new_tokens": max_tokens, "repetition_penalty": repetition_penalty, "streamer": streamer}
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kwargs["do_sample"] = False
    thread = threading.Thread(target=lambda: model.generate(**inputs, **kwargs), daemon=True)
    thread.start()
    for chunk in streamer:
        cleaned = strip_end_markers(chunk)
        if cleaned:
            yield cleaned
    thread.join()


def transformers_generate_stream(model_id: str, adapter_path: str | None, messages: list[dict[str, str]], *, max_tokens: int, temperature: float, top_p: float, repetition_penalty: float = 1.0, reasoning_effort: str = "auto"):
    """Yield text deltas from a Transformers model via TextIteratorStreamer.

    skip_special_tokens is off so <think> blocks survive streaming (they
    are special tokens in reasoning-model tokenizers); chat-template
    end-of-turn markers are stripped instead, in the caller-facing text.
    """
    from transformers import TextIteratorStreamer

    model, tokenizer, device = load_transformers(model_id, adapter_path)
    prompt, _reasoning_control = format_chat_prompt(tokenizer, messages, reasoning_effort)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=False)
    kwargs: dict[str, Any] = {"max_new_tokens": max_tokens, "repetition_penalty": repetition_penalty,
                              "pad_token_id": tokenizer.eos_token_id or tokenizer.pad_token_id, "streamer": streamer}
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kwargs["do_sample"] = False
    thread = threading.Thread(target=lambda: model.generate(**inputs, **kwargs), daemon=True)
    thread.start()
    for chunk in streamer:
        cleaned = strip_end_markers(chunk)
        if cleaned:
            yield cleaned
    thread.join()

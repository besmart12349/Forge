from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import PersistentSettings
from .providers import ProviderError, ProviderRegistry, parse_prompted_action
from .store import PersistentStore
from .multimodal import MultimodalInputError, content_text, normalize_content

SYSTEM_PROMPT_PATH = Path(__file__).with_name("MODEL_SYSTEM.md")
# A memory write needs a request, not a mention of the word "remember".
MEMORY_INTENT = re.compile(
    r"(?:^|[.!?;:,]\s*|\bplease,?\s+|\b(?:want|need) you to\s+|\b(?:can|could|would|will) you\s+(?:please\s+)?)"
    r"(?:remember|save|store)[,:]?\s+(?:that|this|it|my|the|me|i|i'm|we|our)\b"
    r"|\b(?:save|store) (?:this|that)\b|\bkeep a note\b|\b(?:don't|do not) forget\b",
    re.I | re.M,
)
# The only question form that still asks for a write: "Can you remember that I ...?"
MEMORY_POLITE_QUESTION = re.compile(
    r"\b(?:can|could|would|will) you\s+(?:please\s+)?remember,?\s+that\s+(?:i|i'm|my|we|our)\b", re.I,
)
REMINDER_INTENT = re.compile(r"\b(remind me|set (?:a )?reminder|schedule (?:a )?reminder|create (?:a )?reminder)\b", re.I)
CANCEL_INTENT = re.compile(r"\b(cancel|delete)\b.*\b(reminder|automation)\b", re.I)
MEMORY_NEGATION = re.compile(
    r"\b(?:don't|do not|never|stop)\s+(?:(?:please|want|need|you|to|ever)\s+){0,4}(?:remember|save|store|keep)\b",
    re.I,
)
REMINDER_NEGATION = re.compile(
    r"\b(?:don't|do not|never|stop)\s+(?:(?:please|want|need|you|to|ever|me)\s+){0,5}(?:remind|set|schedule|create|cancel|delete)\b",
    re.I,
)
RUNTIME_TOOL_INTENT = re.compile(
    r"\b(what time|current time|what day|what date|today|tomorrow|yesterday|"
    r"next week|next month|remember|save this|save that|store this|remind me|"
    r"set (?:a )?reminder|schedule (?:a )?reminder|list reminders|cancel reminder)\b",
    re.I,
)


def _authorized_intent(message: str, intent: re.Pattern, negation: re.Pattern) -> bool:
    """Fail closed when an apparent action request is explicitly negated."""
    if not isinstance(message, str) or not intent.search(message):
        return False
    if negation.search(message):
        return False
    if intent is not MEMORY_INTENT:
        return True
    # Judge each sentence on its own, so a later question does not cancel a request.
    return any(
        intent.search(sentence)
        and (not sentence.rstrip().endswith("?") or MEMORY_POLITE_QUESTION.search(sentence))
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", message)
    )


def _tool(name: str, description: str, properties: dict | None = None, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        },
    }


TOOLS = [
    _tool("get_local_time", "Return the authoritative current date, time, weekday, UTC offset, and timezone for the configured device. Use for current-time questions and relative scheduling."),
    _tool("search_memory", "Search the user's explicitly saved Recursive memories for relevant facts.", {
        "query": {"type": "string", "description": "Short subject or keywords to search for."},
    }, ["query"]),
    _tool("remember_fact", "Save a fact only when the user explicitly asked Recursive to remember, save, store, or keep it as a note.", {
        "content": {"type": "string", "description": "The exact concise fact the user asked to save."},
    }, ["content"]),
    _tool("create_reminder", "Create a local reminder only when the user explicitly asked to be reminded. due_at must be ISO-8601 with a UTC offset.", {
        "due_at": {"type": "string", "description": "Future ISO-8601 local datetime including its UTC offset."},
        "message": {"type": "string", "description": "What the user wants to be reminded about."},
    }, ["due_at", "message"]),
    _tool("list_reminders", "List scheduled, completed, and cancelled reminders."),
    _tool("cancel_reminder", "Cancel one pending reminder using its ID.", {
        "reminder_id": {"type": "string", "description": "ID returned by list_reminders."},
    }, ["reminder_id"]),
]


class PersistentHarnessError(RuntimeError):
    pass


class PersistentHarness:
    def __init__(self, store: PersistentStore, settings_provider, provider_registry: ProviderRegistry | None = None):
        self.store = store
        self.settings_provider = settings_provider
        self.providers = provider_registry or ProviderRegistry(store.home / "providers.json")

    def _current_time(self, settings: PersistentSettings) -> dict[str, str]:
        now = datetime.now(ZoneInfo(settings.timezone))
        return {
            "local_iso": now.isoformat(timespec="seconds"),
            "local_date": now.date().isoformat(),
            "local_time": now.strftime("%H:%M:%S"),
            "weekday": now.strftime("%A"),
            "timezone": settings.timezone,
            "utc_iso": now.astimezone(ZoneInfo("UTC")).isoformat(timespec="seconds"),
        }

    def _system_message(self, user_message: str, settings: PersistentSettings, provider_id: str = "", model: str = "") -> str:
        base = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
        memory_lines = []
        if settings.memory_enabled:
            for item in self.store.search_memories(user_message, limit=5):
                memory_lines.append(f"- {item['content']}")
        context = [
            "CONTINUUM RUNTIME CONTEXT (authoritative; use this instead of guessing):",
            json.dumps(self._current_time(settings), ensure_ascii=False),
            f"ACTIVE PROVIDER: {provider_id or settings.provider_id}",
            f"ACTIVE MODEL: {model or settings.model or 'provider default'}",
        ]
        context.extend(["RELEVANT SAVED MEMORIES:", *memory_lines] if memory_lines else ["No matching saved memories were retrieved."])
        context.append("Memory writes are only permitted when the latest user message explicitly asks to save or remember something.")
        context.append("Automation creation is only permitted when the latest user message explicitly asks for a reminder.")
        return base + "\n\n" + "\n".join(context)

    def _dispatch(self, name: str, args: dict, latest_user_message: str, settings: PersistentSettings) -> dict:
        store = self.store
        clock = lambda: self._current_time(settings)
        if name == "get_local_time":
            if args:
                raise ValueError("get_local_time takes no arguments.")
            return {"ok": True, **clock()}
        if name == "search_memory":
            if set(args) != {"query"} or not isinstance(args["query"], str):
                raise ValueError("search_memory requires only a text query.")
            if not settings.memory_enabled:
                return {"ok": False, "error": "Continuum memory is disabled in settings."}
            return {"ok": True, "memories": store.search_memories(args["query"], limit=5)}
        if name == "remember_fact":
            if set(args) != {"content"} or not isinstance(args["content"], str):
                raise ValueError("remember_fact requires only content.")
            if not settings.memory_enabled:
                return {"ok": False, "error": "Continuum memory is disabled in settings."}
            if not _authorized_intent(latest_user_message, MEMORY_INTENT, MEMORY_NEGATION):
                return {"ok": False, "error": "The user did not explicitly ask to save a memory."}
            return {"ok": True, "saved_memory": store.add_memory(args["content"])}
        if name == "create_reminder":
            if set(args) != {"due_at", "message"} or not all(isinstance(args[k], str) for k in args):
                raise ValueError("create_reminder requires due_at and message strings only.")
            if not _authorized_intent(latest_user_message, REMINDER_INTENT, REMINDER_NEGATION):
                return {"ok": False, "error": "The user did not explicitly request a reminder."}
            try:
                due_at = datetime.fromisoformat(args["due_at"].replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError("due_at must be a valid ISO-8601 datetime.") from exc
            if due_at.tzinfo is None or due_at.utcoffset() is None:
                raise ValueError("due_at must include a timezone offset.")
            return {"ok": True, "reminder": store.create_reminder(due_at, args["message"], settings.timezone)}
        if name == "list_reminders":
            if args:
                raise ValueError("list_reminders takes no arguments.")
            return {"ok": True, "reminders": store.list_automations()}
        if name == "cancel_reminder":
            if set(args) != {"reminder_id"} or not isinstance(args["reminder_id"], str):
                raise ValueError("cancel_reminder requires only reminder_id.")
            if not _authorized_intent(latest_user_message, CANCEL_INTENT, REMINDER_NEGATION):
                return {"ok": False, "error": "The user did not explicitly ask to cancel a reminder."}
            cancelled = store.cancel_automation(args["reminder_id"])
            return {"ok": cancelled, "message": "Reminder cancelled." if cancelled else "No pending reminder with that ID."}
        raise ValueError(f"Tool is not allow-listed: {name}")

    def chat(self, message: str | list[dict], history: list[dict] | None = None,
             provider_id: str | None = None, model: str | None = None) -> dict:
        try:
            safe_message = normalize_content(message)
            message_text = content_text(safe_message)
            settings = self.settings_provider()
            safe_history = []
            for item in (history or [])[-20:]:
                if (not isinstance(item, dict)
                        or item.get("role") not in {"user", "assistant"}
                        or "content" not in item):
                    raise MultimodalInputError("History may contain only user and assistant messages.")
                safe_history.append({
                    "role": item["role"],
                    "content": normalize_content(item["content"]),
                })
        except MultimodalInputError as exc:
            raise ValueError(str(exc)) from exc
        try:
            selected_provider = provider_id or settings.provider_id
            client = self.providers.client(selected_provider)
            model_name = model or settings.model or client.model
            if not model_name:
                raise ProviderError("Choose a model for this provider before starting a chat.")
            messages = [{
                "role": "system",
                "content": self._system_message(message_text, settings, selected_provider, model_name),
            }]
            messages.extend(safe_history)
            messages.append({"role": "user", "content": safe_message})
            tool_events = []
            prompted = client.profile.get("tool_mode") == "prompted"
            for _ in range(settings.max_tool_rounds + 1):
                response = client.chat(
                    model_name, messages, TOOLS, timeout=settings.request_timeout,
                    force_prompted=prompted,
                )
                calls = response["tool_calls"]
                used_native_tools = bool(response["native_tools"] and calls)
                may_fallback = client.profile.get("tool_mode", "auto") == "auto"
                if not calls and may_fallback and not prompted and response["native_tools"] and RUNTIME_TOOL_INTENT.search(message_text):
                    prompted = True
                    messages.append(client.assistant_history_message(response))
                    messages.append({
                        "role": "user",
                        "content": "Before finalizing, check whether a Continuum tool is required. If it is, emit exactly one registered action envelope. If no tool is needed, answer normally. Do not claim any action has run.",
                    })
                    continue
                if not calls:
                    prompted_action = parse_prompted_action(response["content"])
                    if prompted_action:
                        calls = [prompted_action]
                        prompted = True
                        messages.append({"role": "assistant", "content": response["content"]})
                if not calls:
                    return {
                        "response": response["content"],
                        "provider": selected_provider,
                        "model": model_name,
                        "tool_events": tool_events,
                        "timestamp": self._current_time(settings),
                    }
                if used_native_tools:
                    messages.append(client.assistant_history_message(response))
                for call in calls:
                    name = call.get("name", "")
                    arguments = call.get("arguments", {})
                    try:
                        result = self._dispatch(name, arguments, message_text, settings)
                    except Exception as exc:
                        result = {"ok": False, "error": str(exc)[:500]}
                    tool_events.append({"tool": name, "result": result})
                    if used_native_tools:
                        messages.append(client.tool_result_message(call, name, result))
                    else:
                        messages.append({
                            "role": "user",
                            "content": f"Result from registered action {name}: {json.dumps(result, ensure_ascii=False)}\nContinue the response. Do not repeat the action unless it is still required.",
                        })
            return {
                "response": "I reached the Continuum tool-call limit for this turn. Please break the request into a smaller step.",
                "provider": selected_provider,
                "model": model_name,
                "tool_events": tool_events,
                "timestamp": self._current_time(settings),
            }
        except ProviderError as exc:
            raise PersistentHarnessError(str(exc)) from exc

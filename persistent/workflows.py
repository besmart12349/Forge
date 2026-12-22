from __future__ import annotations

import platform
import subprocess
import threading
from typing import Any

from .store import PersistentStore


def _applescript_text(value: str) -> str:
    """Quote plain text for an AppleScript string literal."""
    value = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return " ".join(value.splitlines())[:1000]


class AutomationScheduler:
    """Always-on reminder runner. It executes registered handlers only, never model code."""

    def __init__(self, store: PersistentStore, settings_provider, poll_seconds: float = 2.0):
        self.store = store
        self.settings_provider = settings_provider
        self.poll_seconds = max(1.0, min(poll_seconds, 30.0))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="persistent-automation", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)

    def _deliver_reminder(self, automation: dict[str, Any]) -> None:
        settings = self.settings_provider()
        title = str(automation.get("title") or "Persistent reminder")[:80]
        message = str(automation.get("message") or "")[:1000]
        self.store.add_event("reminder_due", f"{title}: {message}")
        if not settings.notifications_enabled:
            return
        if platform.system() == "Darwin":
            script = f'display notification "{_applescript_text(message)}" with title "{_applescript_text(title)}"'
            subprocess.run(
                ["osascript", "-e", script],
                check=True, capture_output=True, text=True, timeout=8,
            )

    def run_once(self) -> int:
        # Load settings before claiming: a damaged settings file must not consume the
        # retry budget and permanently fail pending reminders.
        self.settings_provider()
        due = self.store.claim_due_automations()
        for automation in due:
            try:
                # This is the only workflow action in the first release.
                self._deliver_reminder(automation)
                self.store.finish_automation(automation["id"], success=True)
            except Exception as exc:
                self.store.finish_automation(automation["id"], success=False, error=str(exc))
        return len(due)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.run_once()
            except Exception as exc:
                try:
                    self.store.add_event("scheduler_error", str(exc))
                except Exception:
                    pass  # A locked or full database must not kill the scheduler thread.
            self._stop.wait(self.poll_seconds)

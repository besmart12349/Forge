"""Regression tests for Continuum harness attachment, guards, and failure classification."""
from __future__ import annotations

import http.client
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from persistent.config import PersistentSettings
from persistent.harness import MEMORY_INTENT, MEMORY_NEGATION, _authorized_intent
from persistent.perseverance import _progress_fingerprint
from persistent.providers import ProviderClient, ProviderError
from persistent.time_budget import parse_requested_duration


class DurationInferenceTests(unittest.TestCase):
    def test_explicit_work_windows_are_still_detected(self):
        self.assertEqual(parse_requested_duration("Work on this for 2 hrs."), 7200)
        self.assertEqual(parse_requested_duration("Keep going for 90 minutes"), 5400)
        self.assertEqual(parse_requested_duration("Spend 3 days on the survey"), 3 * 86400)

    def test_descriptive_quantities_do_not_create_deadlines(self):
        for prompt in (
            "Summarize this 90-minute lecture.",
            "Compare the 3 d and 4 h figures in the table.",
            "Write a 2 hour meeting agenda.",
            "Work until it is excellent.",
        ):
            self.assertIsNone(parse_requested_duration(prompt), prompt)


class MemoryIntentTests(unittest.TestCase):
    def _allowed(self, message):
        return _authorized_intent(message, MEMORY_INTENT, MEMORY_NEGATION)

    def test_imperative_save_requests_are_authorized(self):
        self.assertTrue(self._allowed("Please remember that I prefer tea."))
        self.assertTrue(self._allowed("Remember that I like tea"))
        self.assertTrue(self._allowed("Save this: my dog is Max"))
        self.assertTrue(self._allowed("I want you to remember my name"))

    def test_mentions_and_questions_do_not_authorize_writes(self):
        self.assertFalse(self._allowed("Do you remember that film?"))
        self.assertFalse(self._allowed("Can you remember that movie?"))
        self.assertFalse(self._allowed("What is the capital of France?"))
        self.assertFalse(self._allowed("Don't remember this fact."))


class IntentRegressionTests(unittest.TestCase):
    def test_common_save_phrasings_are_authorized(self):
        for message in (
            "Please remember, I'm allergic to peanuts.",
            "Remember I like tea.",
            "Can you remember that I prefer tea?",
            "Remember that I fly Tuesdays. What's the weather?",
        ):
            self.assertTrue(_authorized_intent(message, MEMORY_INTENT, MEMORY_NEGATION), message)

    def test_subject_durations_do_not_create_deadlines(self):
        self.assertIsNone(parse_requested_duration("Plan a trip to Tokyo for 3 days."))
        self.assertIsNone(parse_requested_duration("What happens to the body after fasting for 48 hours?"))


class SchedulerSettingsTests(unittest.TestCase):
    def test_damaged_settings_do_not_consume_reminder_attempts(self):
        from persistent.config import SettingsUnavailable
        from persistent.workflows import AutomationScheduler

        store = mock.Mock()
        scheduler = AutomationScheduler(store, mock.Mock(side_effect=SettingsUnavailable("bad")))
        with self.assertRaises(SettingsUnavailable):
            scheduler.run_once()
        store.claim_due_automations.assert_not_called()


class ProviderFailureClassificationTests(unittest.TestCase):
    def _client(self, env_name=None):
        profile = {
            "id": "test-provider", "type": "openai_compatible", "base_url": "http://127.0.0.1:9/v1",
            "default_model": "m", "tool_mode": "auto", "options": {}, "enabled": True,
        }
        if env_name:
            profile["api_key_env"] = env_name
        return ProviderClient(profile)

    def test_missing_api_key_is_a_non_retryable_configuration_error(self):
        name = "CONTINUUM_TEST_MISSING_KEY_XYZ"
        os.environ.pop(name, None)
        with self.assertRaises(ProviderError) as ctx:
            self._client(name)
        self.assertIs(ctx.exception.retryable, False)

    def test_connection_reset_is_mapped_to_a_transport_provider_error(self):
        client = self._client()
        with mock.patch("urllib.request.urlopen", side_effect=ConnectionResetError("reset")):
            with self.assertRaises(ProviderError) as ctx:
                client._request("POST", "http://127.0.0.1:9/v1/chat/completions", {"x": 1})
        self.assertIsNone(ctx.exception.status)
        self.assertIsNone(ctx.exception.retryable)

    def test_truncated_response_is_mapped_to_a_transport_provider_error(self):
        client = self._client()
        with mock.patch("urllib.request.urlopen", side_effect=http.client.IncompleteRead(b"")):
            with self.assertRaises(ProviderError):
                client._request("GET", "http://127.0.0.1:9/v1/models")


class ProgressGuardTests(unittest.TestCase):
    def test_timestamp_only_changes_are_not_progress(self):
        before = {"auto_handoff": {"summary": "same", "created_at_utc": "2026-01-01T00:00:00+00:00"}}
        after = {"auto_handoff": {"summary": "same", "created_at_utc": "2026-01-01T00:00:09+00:00"}}
        self.assertEqual(_progress_fingerprint(before), _progress_fingerprint(after))

    def test_runtime_meta_is_ignored_but_content_changes_count(self):
        base = {"objective": "x", "_continuum_runtime": {"provider_retry_count": 2}}
        self.assertEqual(_progress_fingerprint(base), _progress_fingerprint({"objective": "x"}))
        self.assertNotEqual(_progress_fingerprint(base), _progress_fingerprint({"objective": "y"}))


class SettingsTests(unittest.TestCase):
    def test_malformed_timezone_is_a_settings_error_not_a_crash(self):
        for bad in ("../../etc/passwd", "Not/A_Zone\x00"):
            with self.assertRaises(ValueError):
                PersistentSettings.from_mapping({"timezone": bad})


class TaskCallCeilingTests(unittest.TestCase):
    def setUp(self):
        from persistent.store import PersistentStore
        self.tmp = tempfile.TemporaryDirectory()
        self.store = PersistentStore(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_recorded_calls_require_the_live_lease_token(self):
        task = self.store.create_task("t", "Do the work.", "balanced")
        claimed = self.store.claim_task(task["id"])
        self.assertTrue(self.store.record_model_call(task["id"], claimed["lease_token"]))
        self.assertFalse(self.store.record_model_call(task["id"], "stale-token"))
        self.assertEqual(self.store.get_task(task["id"])["model_calls"], 1)

    def test_claim_refuses_once_the_lifetime_ceiling_is_reached(self):
        from persistent.store import TASK_MODEL_CALL_CEILING
        task = self.store.create_task("t", "Work for 2 hours.", "unlimited")
        with self.store._db() as db:
            db.execute("UPDATE tasks SET model_calls=? WHERE id=?", (TASK_MODEL_CALL_CEILING, task["id"]))
        result = self.store.claim_task(task["id"])
        self.assertTrue(result.get("exhausted"))
        after = self.store.get_task(task["id"])
        self.assertEqual(after["status"], "paused")
        self.assertIn("ceiling", after["pause_reason"])


class SettingsFailureTests(unittest.TestCase):
    def test_damaged_settings_file_is_reported_as_settings_unavailable(self):
        from persistent import api
        with tempfile.TemporaryDirectory() as home:
            damaged = Path(home) / "settings.json"
            damaged.write_text("{not json", encoding="utf-8")
            with mock.patch.object(api, "SETTINGS_PATH", damaged):
                with self.assertRaises(api.SettingsUnavailable):
                    api.get_settings()
                health = api.health()
            self.assertFalse(health["ok"])
            self.assertIn("settings_error", health)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from persistent.config import PersistentSettings
from persistent.harness import PersistentHarness
from persistent.store import PersistentStore


class PersistentConfigTests(unittest.TestCase):
    def test_timezone_is_validated(self):
        settings = PersistentSettings.from_mapping({"timezone": "America/New_York"})
        self.assertEqual(settings.timezone, "America/New_York")

    def test_provider_id_and_model_can_be_selected(self):
        settings = PersistentSettings.from_mapping({
            "provider_id": "openai-compatible",
            "model": "organization/model-name",
        })
        self.assertEqual(settings.provider_id, "openai-compatible")
        self.assertEqual(settings.model, "organization/model-name")

    def test_unknown_setting_is_rejected(self):
        with self.assertRaises(ValueError):
            PersistentSettings.from_mapping({"allow_shell": True})


class PersistentStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = PersistentStore(Path(self.temporary.name))

    def tearDown(self):
        self.temporary.cleanup()

    def test_existing_reminder_database_gets_delivery_recovery_columns(self):
        legacy_home = Path(self.temporary.name) / "legacy"
        legacy_home.mkdir()
        connection = sqlite3.connect(legacy_home / "persistent.sqlite3")
        connection.execute(
            """CREATE TABLE automations (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, due_at_utc TEXT NOT NULL,
                timezone TEXT NOT NULL, message TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL, fired_at TEXT
            )"""
        )
        connection.commit()
        connection.close()
        upgraded = PersistentStore(legacy_home)
        with upgraded._db() as db:
            columns = {row["name"] for row in db.execute("PRAGMA table_info(automations)")}
        self.assertTrue({"processing_started_at", "next_attempt_at", "last_error"}.issubset(columns))

    def test_memory_persists_and_is_searchable(self):
        saved = self.store.add_memory("The preferred editor is Visual Studio Code.", ["tools"])
        matches = self.store.search_memories("preferred editor")
        self.assertEqual(matches[0]["id"], saved["id"])
        self.assertEqual(self.store.list_memories()[0]["content"], saved["content"])

    def test_memory_can_be_deleted(self):
        saved = self.store.add_memory("Delete this test memory.")
        self.assertTrue(self.store.delete_memory(saved["id"]))
        self.assertEqual(self.store.list_memories(), [])

    def test_reminder_requires_timezone_and_future_time(self):
        naive = datetime.now() + timedelta(minutes=10)
        with self.assertRaises(ValueError):
            self.store.create_reminder(naive, "Test", "UTC")
        with self.assertRaises(ValueError):
            self.store.create_reminder(datetime.now(timezone.utc) - timedelta(minutes=1), "Test", "UTC")

    def test_due_reminder_can_be_claimed_and_completed(self):
        due = datetime.now(timezone.utc) + timedelta(minutes=5)
        reminder = self.store.create_reminder(due, "Test reminder", "UTC")
        claimed = self.store.claim_due_automations(now=due + timedelta(seconds=1))
        self.assertEqual([item["id"] for item in claimed], [reminder["id"]])
        self.store.finish_automation(reminder["id"], success=True)
        status = next(item for item in self.store.list_automations() if item["id"] == reminder["id"])
        self.assertEqual(status["status"], "completed")

    def test_cancel_only_pending_reminders(self):
        due = datetime.now(timezone.utc) + timedelta(minutes=5)
        reminder = self.store.create_reminder(due, "Cancel me", "UTC")
        self.assertTrue(self.store.cancel_automation(reminder["id"]))
        self.assertFalse(self.store.cancel_automation(reminder["id"]))


    def test_stale_processing_reminder_is_recovered_after_restart(self):
        due = datetime.now(timezone.utc) + timedelta(minutes=5)
        reminder = self.store.create_reminder(due, "Recover me", "UTC")
        first_time = due + timedelta(seconds=1)
        first_claim = self.store.claim_due_automations(now=first_time)
        self.assertEqual(first_claim[0]["attempts"], 1)
        stale_time = first_time + timedelta(seconds=61)
        recovered_claim = self.store.claim_due_automations(now=stale_time)
        self.assertEqual([item["id"] for item in recovered_claim], [reminder["id"]])
        self.assertEqual(recovered_claim[0]["attempts"], 2)
        self.assertEqual(recovered_claim[0]["status"], "processing")
        self.assertEqual(self.store.finish_automation(reminder["id"], success=True, now=stale_time), "completed")

    def test_reminder_delivery_retries_are_bounded_and_backed_off(self):
        due = datetime.now(timezone.utc) + timedelta(minutes=5)
        reminder = self.store.create_reminder(due, "Retry me", "UTC")
        first_time = due + timedelta(seconds=1)
        first = self.store.claim_due_automations(now=first_time)
        self.assertEqual(first[0]["attempts"], 1)
        self.assertEqual(
            self.store.finish_automation(reminder["id"], False, "temporary failure", now=first_time),
            "pending",
        )
        self.assertEqual(self.store.claim_due_automations(now=first_time + timedelta(seconds=14)), [])
        second_time = first_time + timedelta(seconds=16)
        second = self.store.claim_due_automations(now=second_time)
        self.assertEqual(second[0]["attempts"], 2)
        self.assertEqual(self.store.finish_automation(reminder["id"], False, "still failing", now=second_time), "pending")
        third_time = second_time + timedelta(seconds=31)
        third = self.store.claim_due_automations(now=third_time)
        self.assertEqual(third[0]["attempts"], 3)
        self.assertEqual(self.store.finish_automation(reminder["id"], False, "final failure", now=third_time), "failed")
        saved = next(item for item in self.store.list_automations() if item["id"] == reminder["id"])
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["attempts"], 3)
        self.assertEqual(saved["last_error"], "final failure")


class ContinuumTaskStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.home = Path(self.temporary.name)
        self.store = PersistentStore(self.home)

    def tearDown(self):
        self.temporary.cleanup()

    def test_task_is_durable_and_starts_queued(self):
        task = self.store.create_task("Research task", "Compare three approaches.", "unlimited")
        reopened = PersistentStore(self.home).get_task(task["id"])
        self.assertEqual(reopened["status"], "queued")
        self.assertEqual(reopened["perseverance_mode"], "unlimited")
        self.assertEqual(reopened["checkpoint"], {})
        self.assertEqual(reopened["revision"], 1)

    def test_task_checkpoint_requires_running_state_and_revision(self):
        task = self.store.create_task("Build", "Build a test.")
        self.assertIsNone(self.store.save_task_checkpoint(task["id"], {"step": 1}))
        running = self.store.transition_task(task["id"], "running", expected_revision=1)
        saved = self.store.save_task_checkpoint(task["id"], {"step": 2, "notes": ["done"]}, running["revision"])
        self.assertEqual(saved["checkpoint"]["step"], 2)
        self.assertEqual(saved["revision"], running["revision"] + 1)
        self.assertIsNone(self.store.save_task_checkpoint(task["id"], {"step": 3}, running["revision"]))

    def test_task_transitions_enforce_lifecycle_and_terminal_states(self):
        task = self.store.create_task("Task", "Do work.")
        running = self.store.transition_task(task["id"], "running")
        paused = self.store.transition_task(task["id"], "paused", expected_revision=running["revision"])
        resumed = self.store.transition_task(task["id"], "running", expected_revision=paused["revision"])
        completed = self.store.transition_task(task["id"], "completed", result="Finished.", expected_revision=resumed["revision"])
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["attempts"], 2)
        with self.assertRaises(ValueError):
            self.store.transition_task(task["id"], "running")

    def test_failed_task_can_be_requeued_and_retried(self):
        task = self.store.create_task("Retry", "Retry safely.")
        running = self.store.transition_task(task["id"], "running")
        failed = self.store.transition_task(task["id"], "failed", error="temporary provider failure", expected_revision=running["revision"])
        queued = self.store.transition_task(task["id"], "queued", expected_revision=failed["revision"])
        self.assertIsNone(queued["last_error"])
        self.assertEqual(queued["status"], "queued")

    def test_task_events_are_durable_ordered_and_cursor_addressable(self):
        task = self.store.create_task("Stream", "Emit progress.", model="sample/model")
        self.assertEqual(task["model"], "sample/model")
        first = self.store.append_task_event(task["id"], "task.started", {"model": "sample/model"})
        second = self.store.append_task_event(task["id"], "message.delta", {"delta": "Hello"})
        self.assertLess(first["seq"], second["seq"])
        reopened = PersistentStore(self.home)
        events = reopened.list_task_events(task["id"], after_seq=first["seq"])
        self.assertEqual([event["seq"] for event in events], [second["seq"]])
        self.assertEqual(events[0]["data"]["delta"], "Hello")
        bounds = reopened.task_event_bounds(task["id"])
        self.assertEqual(bounds, {"first_seq": first["seq"], "last_seq": second["seq"]})

    def test_recoverable_task_query_includes_running_and_slice_paused_jobs(self):
        running = self.store.create_task("Running", "Resume after restart.")
        self.store.transition_task(running["id"], "running")
        paused = self.store.create_task("Paused", "Continue next slice.")
        self.store.transition_task(paused["id"], "paused", error="Execution slice budget reached.")
        completed = self.store.create_task("Completed", "Do not recover.")
        completed_running = self.store.transition_task(completed["id"], "running")
        self.store.transition_task(
            completed["id"], "completed", result="Finished.",
            expected_revision=completed_running["revision"],
        )
        recovered = {task["id"] for task in self.store.list_recoverable_tasks()}
        self.assertEqual(recovered, {running["id"], paused["id"]})

    def test_queued_autostart_tasks_are_recovered_after_restart(self):
        automatic = self.store.create_task(
            "Request accepted", "Resume even after crash.", auto_start=True,
        )
        manual = self.store.create_task(
            "Manual task", "Do not start automatically.",
        )
        recovered = {task["id"] for task in PersistentStore(self.home).list_recoverable_tasks()}
        self.assertIn(automatic["id"], recovered)
        self.assertNotIn(manual["id"], recovered)

    def test_autostart_transient_provider_failures_are_recoverable_not_genuine_pauses(self):
        automatic = self.store.create_task("Retry", "Transient provider error.", auto_start=True)
        self.store.transition_task(
            automatic["id"], "paused",
            error="Temporary provider failure; safe retry 1/3: timeout",
        )
        manual = self.store.create_task("Wait", "Needs user input.", auto_start=True)
        self.store.transition_task(manual["id"], "paused", error="Need user input.")
        recovered = {task["id"] for task in self.store.list_recoverable_tasks()}
        self.assertIn(automatic["id"], recovered)
        self.assertNotIn(manual["id"], recovered)

    def test_autostart_can_be_enabled_for_queued_task(self):
        task = self.store.create_task("Start", "Start after crash.")
        updated = self.store.enable_task_autostart(task["id"])
        self.assertEqual(updated["auto_start"], 1)
        self.assertIn(task["id"], {item["id"] for item in self.store.list_recoverable_tasks()})

    def test_completed_task_requires_a_nonempty_final_result(self):
        task = self.store.create_task("No false completion", "Must have result.")
        running = self.store.transition_task(task["id"], "running")
        with self.assertRaisesRegex(ValueError, "non-empty final result"):
            self.store.transition_task(
                task["id"], "completed", expected_revision=running["revision"],
            )
        with self.assertRaisesRegex(ValueError, "non-empty final result"):
            self.store.commit_task_step(
                task["id"], self.store.claim_task(task["id"])["lease_token"],
                running["revision"], {}, status="completed",
            )

    def test_task_events_reject_oversized_or_nonfinite_payloads(self):
        task = self.store.create_task("Bounded events", "Test event limits.")
        with self.assertRaises(ValueError):
            self.store.append_task_event(task["id"], "progress.delta", {"text": "x" * 33000})
        with self.assertRaises(ValueError):
            self.store.append_task_event(task["id"], "progress.delta", {"value": float("nan")})

    def test_task_checkpoint_size_is_bounded(self):
        task = self.store.create_task("Bounded", "Test limits.")
        running = self.store.transition_task(task["id"], "running")
        with self.assertRaises(ValueError):
            self.store.save_task_checkpoint(task["id"], {"large": "x" * 70000}, running["revision"])


class PersistentHarnessPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = PersistentStore(Path(self.temporary.name))
        self.settings = PersistentSettings.from_mapping({"timezone": "UTC"})
        self.harness = PersistentHarness(self.store, lambda: self.settings)

    def tearDown(self):
        self.temporary.cleanup()

    def test_memory_write_requires_explicit_user_intent(self):
        result = self.harness._dispatch(
            "remember_fact", {"content": "A stored fact."}, "Tell me about this.",
            self.settings,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(self.store.list_memories(), [])

    def test_memory_write_succeeds_after_explicit_request(self):
        result = self.harness._dispatch(
            "remember_fact", {"content": "A stored fact."}, "Please remember this fact.",
            self.settings,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(len(self.store.list_memories()), 1)

    def test_reminder_write_requires_explicit_request(self):
        due = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        result = self.harness._dispatch(
            "create_reminder", {"due_at": due, "message": "Test"},
            "What time is it?", self.settings,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(self.store.list_automations(), [])

    def test_negated_memory_instructions_never_write(self):
        for message in ("Don't remember this fact.", "I do not want you to save this.", "Never store this note."):
            with self.subTest(message=message):
                result = self.harness._dispatch(
                    "remember_fact", {"content": "Must not be saved."}, message, self.settings,
                )
                self.assertFalse(result["ok"])
        self.assertEqual(self.store.list_memories(), [])

    def test_negated_reminder_and_cancellation_instructions_are_rejected(self):
        due = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        result = self.harness._dispatch(
            "create_reminder", {"due_at": due, "message": "Must not be created."},
            "Don't remind me to create a reminder.", self.settings,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(self.store.list_automations(), [])
        pending = self.store.create_reminder(datetime.now(timezone.utc) + timedelta(hours=2), "Keep this", "UTC")
        cancelled = self.harness._dispatch(
            "cancel_reminder", {"reminder_id": pending["id"]},
            "Please don't cancel my reminder.", self.settings,
        )
        self.assertFalse(cancelled["ok"])
        self.assertEqual(self.store.list_automations()[0]["status"], "pending")

    def test_affirmative_save_after_dont_forget_is_still_allowed(self):
        result = self.harness._dispatch(
            "remember_fact", {"content": "A fact to retain."},
            "Please don't forget to save this fact.", self.settings,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(len(self.store.list_memories()), 1)

    def test_system_prompt_contains_authoritative_clock(self):
        prompt = self.harness._system_message("What day is it?", self.settings)
        self.assertIn("RUNTIME CONTEXT", prompt)
        self.assertIn('"timezone": "UTC"', prompt)


if __name__ == "__main__":
    unittest.main()

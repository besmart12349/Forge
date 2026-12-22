from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from persistent.config import PersistentSettings
from persistent.perseverance import PerseveranceError, PerseveranceExecutor
from persistent.store import PersistentStore
from persistent.providers import ProviderError


def envelope(action, payload):
    ordered_payload = dict(payload)
    if action in {"continue", "checkpoint"} and "message" in ordered_payload:
        ordered_payload = {"message": ordered_payload.pop("message"), **ordered_payload}
    return json.dumps({"continuum": "1", "action": action, "payload": ordered_payload})


class FakeClient:
    model = "test-model"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0
        self.last_messages = None

    def chat(self, model, messages, tools, timeout=180, json_mode=False):
        if not json_mode:
            raise AssertionError("Perseverance must request JSON mode.")
        self.calls += 1
        self.last_messages = messages
        if tools is not None:
            raise AssertionError("Perseverance must not expose tools until an explicit tool policy exists.")
        if not self.outputs:
            raise AssertionError("Unexpected extra model call.")
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return {"content": output, "tool_calls": []}


class StreamingFakeClient(FakeClient):
    def stream_chat(self, model, messages, timeout=180, json_mode=False, on_delta=None):
        response = self.chat(model, messages, tools=None, timeout=timeout, json_mode=json_mode)
        content = response["content"]
        for index in range(0, len(content), 11):
            if on_delta is not None:
                on_delta(content[index:index + 11])
        return response


class FakeRegistry:
    def __init__(self, client):
        self.fake_client = client

    def client(self, provider_id):
        return self.fake_client


class PerseveranceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = PersistentStore(Path(self.temporary.name))
        self.settings = PersistentSettings.from_mapping({"timezone": "UTC"})
        self.client = FakeClient([])
        self.registry = FakeRegistry(self.client)
        self.executor = PerseveranceExecutor(
            self.store, lambda: self.settings, self.registry,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def task(self, mode="balanced"):
        return self.store.create_task("Research task", "Research the subject.", mode)

    def test_transient_provider_error_is_checkpointed_for_bounded_retry(self):
        self.client.outputs = [
            ProviderError("temporary unavailable", 503),
            envelope("done", {"result": "Completed after safe retry."}),
        ]
        task = self.task()
        first = self.executor.run(task["id"])
        self.assertTrue(first["paused"])
        self.assertTrue(first["retryable"])
        self.assertEqual(first["task"]["status"], "paused")
        self.assertEqual(
            first["task"]["checkpoint"]["_continuum_runtime"]["provider_retry_count"], 1,
        )
        second = self.executor.run(task["id"])
        self.assertEqual(second["task"]["status"], "completed")
        self.assertNotIn("_continuum_runtime", second["task"]["checkpoint"])
        self.assertNotIn("_continuum_runtime", self.client.last_messages[-1]["content"])

    def test_done_completes_task(self):
        self.client.outputs = [envelope("done", {"result": "Verified final answer."})]
        task = self.task()
        result = self.executor.run(task["id"])
        self.assertEqual(result["task"]["status"], "completed")
        self.assertEqual(result["task"]["result"], "Verified final answer.")
        self.assertEqual(result["model_calls"], 1)

    def test_streamed_result_is_persisted_as_incremental_events_then_committed(self):
        streamed = StreamingFakeClient([envelope("done", {"result": "Live streamed final output."})])
        self.executor = PerseveranceExecutor(self.store, lambda: self.settings, FakeRegistry(streamed))
        task = self.task()
        result = self.executor.run(task["id"])
        events = self.store.list_task_events(task["id"])
        deltas = [event["data"]["delta"] for event in events if event["event_type"] == "message.delta"]
        self.assertEqual("".join(deltas), "Live streamed final output.")
        kinds = [event["event_type"] for event in events]
        self.assertLess(kinds.index("message.commit"), kinds.index("task.completed"))
        self.assertEqual(result["task"]["status"], "completed")

    def test_malformed_control_after_partial_stream_emits_reset_and_fails_closed(self):
        malformed = '{"continuum":"1","action":"done","payload":{"result":"Partial answer'
        streamed = StreamingFakeClient([malformed])
        self.executor = PerseveranceExecutor(self.store, lambda: self.settings, FakeRegistry(streamed))
        task = self.task()
        with self.assertRaises(PerseveranceError):
            self.executor.run(task["id"])
        events = self.store.list_task_events(task["id"])
        kinds = [event["event_type"] for event in events]
        self.assertIn("stream.reset", kinds)
        self.assertIn("task.failed", kinds)
        self.assertEqual(self.store.get_task(task["id"])["status"], "failed")

    def test_continue_checkpoint_then_done_loops_model_instances(self):
        self.client.outputs = [
            envelope("continue", {"checkpoint": {"phase": 1}, "message": "First pass complete."}),
            envelope("done", {"result": "Finished after review.", "checkpoint": {"phase": 2}}),
        ]
        task = self.task()
        result = self.executor.run(task["id"])
        self.assertEqual(self.client.calls, 2)
        self.assertEqual(result["task"]["status"], "completed")
        self.assertEqual(result["task"]["checkpoint"], {"phase": 2})

    def test_dream_action_completes_then_runs_separate_dream_pass(self):
        dream_output = {
            "summary": "The task reached a final result.",
            "lessons": ["Keep checkpoints concise."],
            "unresolved_questions": [],
            "suggested_next_steps": ["Review the report."],
        }
        self.client.outputs = [
            envelope("dream", {"result": "Completed report."}),
            json.dumps(dream_output),
        ]
        task = self.task("balanced")
        result = self.executor.run(task["id"])
        self.assertEqual(result["task"]["status"], "completed")
        self.assertEqual(result["task"]["result"], "Completed report.")
        self.assertEqual(result["dream"]["status"], "completed")
        self.assertEqual(result["dream"]["dream"], dream_output)
        self.assertEqual(self.client.calls, 2)

    def test_visible_handoff_message_creates_fallback_dream_checkpoint(self):
        self.client.outputs = [
            envelope("continue", {"message": "Completed source review; next verify the citations."}),
            envelope("done", {"result": "Final report."}),
        ]
        task = self.task()
        result = self.executor.run(task["id"])
        self.assertEqual(result["task"]["status"], "completed")
        self.assertEqual(
            result["task"]["checkpoint"]["auto_handoff"]["summary"],
            "Completed source review; next verify the citations.",
        )
        self.assertEqual(
            result["task"]["checkpoint"]["auto_handoff"]["source"],
            "visible_model_handoff",
        )

    def test_no_progress_loop_is_rejected_and_task_fails(self):
        self.client.outputs = [envelope("continue", {"checkpoint": {}})]
        task = self.task()
        with self.assertRaisesRegex(PerseveranceError, "without changing"):
            self.executor.run(task["id"])
        self.assertEqual(self.store.get_task(task["id"])["status"], "failed")

    def test_balanced_slice_yields_after_four_calls(self):
        self.client.outputs = [
            envelope("continue", {"checkpoint": {"step": n}})
            for n in range(1, 5)
        ]
        task = self.task("balanced")
        result = self.executor.run(task["id"])
        self.assertEqual(result["model_calls"], 4)
        self.assertTrue(result["paused"])
        self.assertEqual(result["task"]["status"], "paused")
        self.assertEqual(result["task"]["checkpoint"], {"step": 4})

    def test_balanced_has_a_five_slice_lifetime_budget(self):
        self.client.outputs = [
            envelope("continue", {"checkpoint": {"slice": slice_no, "step": step}})
            for slice_no in range(1, 6)
            for step in range(1, 5)
        ]
        task = self.task("balanced")
        for _ in range(5):
            result = self.executor.run(task["id"])
            self.assertEqual(result["task"]["status"], "paused")
        with self.assertRaisesRegex(PerseveranceError, "allowance"):
            self.executor.run(task["id"])
        self.assertEqual(self.client.calls, 20)
        self.assertEqual(self.store.get_task(task["id"])["attempts"], 5)

    def test_unlimited_slice_is_still_bounded_to_twelve_calls(self):
        self.client.outputs = [
            envelope("continue", {"checkpoint": {"step": n}})
            for n in range(1, 13)
        ]
        task = self.task("unlimited")
        result = self.executor.run(task["id"])
        self.assertEqual(result["model_calls"], 12)
        self.assertTrue(result["paused"])
        self.assertEqual(result["task"]["status"], "paused")

    def test_off_mode_does_not_resume_paused_tasks(self):
        self.client.outputs = [envelope("continue", {"checkpoint": {"phase": 1}})]
        task = self.task("off")
        result = self.executor.run(task["id"])
        self.assertEqual(result["task"]["status"], "paused")
        with self.assertRaisesRegex(PerseveranceError, "cannot be resumed"):
            self.executor.run(task["id"])

    def test_second_worker_cannot_claim_active_task(self):
        task = self.task()
        first = self.store.claim_task(task["id"])
        second = self.store.claim_task(task["id"])
        self.assertTrue(first["claimed"])
        self.assertTrue(second["busy"])

    def test_expired_worker_lease_can_be_reclaimed_and_fences_stale_worker(self):
        task = self.task()
        first = self.store.claim_task(task["id"])
        with self.store._db() as db:
            db.execute(
                "UPDATE tasks SET lease_until='2000-01-01T00:00:00+00:00' WHERE id=?",
                (task["id"],),
            )
        second = self.store.claim_task(task["id"])
        self.assertTrue(second["claimed"])
        self.assertNotEqual(first["lease_token"], second["lease_token"])
        self.assertIsNone(self.store.commit_task_step(
            task["id"], first["lease_token"], first["revision"], {},
            status="completed", result="Stale result.",
        ))

    def test_expired_worker_at_balanced_limit_becomes_paused_not_stuck_running(self):
        task = self.task("balanced")
        first = self.store.claim_task(task["id"])
        with self.store._db() as db:
            db.execute(
                "UPDATE tasks SET attempts=5,lease_until='2000-01-01T00:00:00+00:00' WHERE id=?",
                (task["id"],),
            )
        claim = self.store.claim_task(task["id"])
        self.assertTrue(claim["exhausted"])
        self.assertEqual(claim["status"], "paused")
        self.assertIn("allowance was exhausted", claim["pause_reason"])
        self.assertIsNone(self.store.commit_task_step(
            task["id"], first["lease_token"], first["revision"], {},
            status="completed", result="Stale result.",
        ))

    def test_user_cancellation_invalidates_active_worker_lease(self):
        task = self.task()
        claimed = self.store.claim_task(task["id"])
        cancelled = self.store.transition_task(
            task["id"], "cancelled", expected_revision=claimed["revision"],
        )
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertIsNone(self.store.commit_task_step(
            task["id"], claimed["lease_token"], claimed["revision"], {},
            status="completed", result="Must not overwrite cancellation.",
        ))

    def test_control_rejects_unknown_fields_and_duplicate_keys(self):
        with self.assertRaises(ValueError):
            self.executor.parse_control('{"continuum":"1","action":"done","payload":{"result":"ok","execute":true}}')
        with self.assertRaises(ValueError):
            self.executor.parse_control('{"continuum":"1","action":"done","action":"pause","payload":{"result":"ok"}}')

    def test_control_envelope_requires_canonical_top_level_and_payload_order(self):
        with self.assertRaisesRegex(ValueError, "ordered continuum"):
            self.executor.parse_control(
                '{"action":"done","continuum":"1","payload":{"result":"Done."}}'
            )
        with self.assertRaisesRegex(ValueError, "first in the payload"):
            self.executor.parse_control(
                '{"continuum":"1","action":"done","payload":{"checkpoint":{},"result":"Done."}}'
            )
        with self.assertRaisesRegex(ValueError, "non-empty and at most 1000"):
            self.executor.parse_control(
                '{"continuum":"1","action":"continue","payload":{"message":"","checkpoint":{"step":1}}}'
            )

    def test_pause_is_durable_and_resumable(self):
        self.client.outputs = [
            envelope("pause", {"reason": "Need source material.", "checkpoint": {"waiting": True}}),
            envelope("done", {"result": "Completed after resume."}),
        ]
        task = self.task()
        first = self.executor.run(task["id"])
        self.assertEqual(first["task"]["status"], "paused")
        self.assertEqual(first["task"]["pause_reason"], "Need source material.")
        self.assertIsNone(first["task"]["last_error"])
        second = self.executor.run(task["id"])
        self.assertEqual(second["task"]["status"], "completed")
        self.assertEqual(self.client.calls, 2)


if __name__ == "__main__":
    unittest.main()

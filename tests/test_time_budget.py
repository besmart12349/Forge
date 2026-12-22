from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from persistent.config import PersistentSettings
from persistent.store import PersistentStore
from persistent.time_budget import compact_handoff, parse_requested_duration, task_clock


class TimeBudgetTests(unittest.TestCase):
    def test_parse_explicit_work_durations(self):
        self.assertEqual(parse_requested_duration("Work on this for 2 hrs."), 7200)
        self.assertEqual(parse_requested_duration("Keep going for 90 minutes"), 5400)
        self.assertIsNone(parse_requested_duration("Work until it is excellent."))

    def test_user_system_prompt_is_a_valid_persistent_setting(self):
        settings = PersistentSettings.from_mapping({
            "timezone": "UTC",
            "user_system_prompt": "Prefer concise, evidence-based answers.",
        })
        self.assertEqual(settings.user_system_prompt, "Prefer concise, evidence-based answers.")
        with self.assertRaises(ValueError):
            PersistentSettings.from_mapping({
                "timezone": "UTC",
                "user_system_prompt": "x" * 12001,
            })

    def test_task_persists_duration_deadline_and_system_prompt(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = PersistentStore(Path(temporary))
            task = store.create_task(
                "Long task", "Research this for 2 hours.",
                "balanced", system_prompt="Use formal technical language.",
            )
            self.assertEqual(task["requested_duration_seconds"], 7200)
            self.assertTrue(task["continue_until_deadline"])
            self.assertEqual(task["system_prompt"], "Use formal technical language.")
            claimed = store.claim_task(task["id"])
            self.assertIsNotNone(claimed["deadline_at"])
            self.assertEqual(claimed["requested_duration_seconds"], 7200)
            self.assertNotEqual(claimed["deadline_at"], claimed["started_at"])

    def test_clock_reports_elapsed_and_remaining_time(self):
        start = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        now = datetime(2026, 1, 1, 12, 30, tzinfo=timezone.utc)
        task = {
            "created_at": start.isoformat(),
            "started_at": start.isoformat(),
            "requested_duration_seconds": 7200,
            "deadline_at": datetime(2026, 1, 1, 14, 0, tzinfo=timezone.utc).isoformat(),
            "continue_until_deadline": True,
        }
        clock = task_clock(task, now, "America/New_York")
        self.assertEqual(clock["elapsed_seconds"], 1800)
        self.assertEqual(clock["remaining_seconds"], 5400)
        self.assertFalse(clock["deadline_reached"])
        self.assertTrue(clock["continue_until_deadline"])
        self.assertEqual(clock["timezone"], "America/New_York")
        self.assertIn("07:30:00-05:00", clock["now_local"])

    def test_host_compaction_preserves_structured_handoff_fields(self):
        checkpoint = {
            "objective": "Finish the report",
            "completed": ["Research A", "Research B"],
            "next_actions": ["Verify citations"],
            "large_notes": "x" * 60000,
        }
        compacted = compact_handoff(checkpoint, max_chars=2000)
        self.assertTrue(compacted["auto_compacted"])
        self.assertEqual(compacted["objective"], "Finish the report")
        self.assertEqual(compacted["next_actions"], ["Verify citations"])
        self.assertLess(len(str(compacted)), 3000)


if __name__ == "__main__":
    unittest.main()

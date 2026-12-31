"""Regression tests for reliable training startup and non-destructive page reloads.

Run from the project root:
    python3 -m unittest tests.test_training_start_reliability -v
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

if not os.environ.get("FORGE_DATA_DIR"):
    import atexit
    os.environ["FORGE_DATA_DIR"] = tempfile.mkdtemp(prefix="forge-training-start-test-")
    atexit.register(shutil.rmtree, os.environ["FORGE_DATA_DIR"], True)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_server():
    spec = importlib.util.spec_from_file_location("forge_training_start_test_server", ROOT / "server.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TrainingStartReliabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = load_server()

    def make_queued_job(self):
        job_id = "start-test-" + uuid.uuid4().hex[:12]
        run_dir = self.server.RUNS / job_id
        run_dir.mkdir(parents=True)
        record_path = run_dir / "run.json"
        record_path.write_text(json.dumps({
            "id": job_id,
            "kind": "training",
            "status": "queued",
            "model": "test/model",
        }), encoding="utf-8")
        self.server.JOBS[job_id] = {
            "id": job_id,
            "kind": "training",
            "status": "queued",
            "logs": [],
        }
        self.addCleanup(self.server.JOBS.pop, job_id, None)
        self.addCleanup(self.server.JOB_THREADS.pop, job_id, None)
        self.addCleanup(shutil.rmtree, run_dir, True)
        return job_id, record_path

    def test_thread_creation_failure_marks_job_and_record_failed(self):
        job_id, record_path = self.make_queued_job()
        with mock.patch.object(
            self.server.threading.Thread,
            "start",
            side_effect=RuntimeError("simulated thread resource exhaustion"),
        ):
            with self.assertRaisesRegex(self.server.HTTPException, "Could not start background worker"):
                self.server._start_job_thread(job_id, lambda: None, "test-" + job_id)

        self.assertEqual(self.server.JOBS[job_id]["status"], "failed")
        self.assertIn("simulated thread resource exhaustion", self.server.JOBS[job_id]["error"])
        self.assertFalse(self.server.JOB_THREADS.get(job_id))
        saved = json.loads(record_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "failed")
        self.assertIn("simulated thread resource exhaustion", saved["error"])

    def test_unexpected_worker_exception_marks_job_and_record_failed(self):
        job_id, record_path = self.make_queued_job()
        started_threads = []
        real_start = self.server.threading.Thread.start

        def capture_and_start(thread):
            started_threads.append(thread)
            return real_start(thread)

        def fail_worker():
            raise ValueError("simulated worker crash")

        with mock.patch.object(self.server.threading.Thread, "start", autospec=True, side_effect=capture_and_start):
            self.server._start_job_thread(job_id, fail_worker, "test-" + job_id)

        self.assertEqual(len(started_threads), 1)
        started_threads[0].join(timeout=3)
        self.assertFalse(started_threads[0].is_alive())
        self.assertEqual(self.server.JOBS[job_id]["status"], "failed")
        self.assertIn("simulated worker crash", self.server.JOBS[job_id]["error"])
        saved = json.loads(record_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "failed")
        self.assertIn("simulated worker crash", saved["error"])

    def test_worker_failure_does_not_overwrite_terminal_job(self):
        job_id, record_path = self.make_queued_job()
        self.server.JOBS[job_id]["status"] = "completed"
        saved = json.loads(record_path.read_text(encoding="utf-8"))
        saved["status"] = "completed"
        record_path.write_text(json.dumps(saved), encoding="utf-8")

        with self.server.LOCK:
            self.server._mark_background_job_failed_locked(job_id, "late worker exception")

        self.assertEqual(self.server.JOBS[job_id]["status"], "completed")
        self.assertNotIn("error", self.server.JOBS[job_id])
        self.assertEqual(json.loads(record_path.read_text(encoding="utf-8"))["status"], "completed")

    def test_normal_page_startup_does_not_call_destructive_reset(self):
        page = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("forgeReloadResetPromise", page)
        self.assertNotIn('/api/reload-reset', page)
        self.assertIn("loadDatasets();loadJobs();loadMetrics();", page)


if __name__ == "__main__":
    unittest.main()

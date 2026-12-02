"""AutoTrain pipeline, loss history, and the benchmark list. Offline: MLX, Docker, and training are stubbed."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path
from unittest import mock

import os as _os, tempfile as _tempfile
if not _os.environ.get("FORGE_DATA_DIR"):  # never write test data into the real workspace
    import atexit as _atexit, shutil as _shutil
    _os.environ["FORGE_DATA_DIR"] = _tempfile.mkdtemp(prefix="forge-test-data-")
    _atexit.register(_shutil.rmtree, _os.environ["FORGE_DATA_DIR"], True)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = importlib.import_module("server")

    def test_each_new_step_adds_one_loss_point(self):
        job = {"iterations": 100, "progress": 0, "step": 0}
        line = "Iter 10: Train loss 2.345, Learning Rate 1.000e-05, It/sec 0.512, Tokens/sec 456.789, Trained Tokens 1234, Peak mem 4.5 GB"
        self.server._apply_line(job, line)
        self.server._apply_line(job, line)  # same step again: no duplicate point
        self.server._apply_line(job, "Iter 20: Train loss 2.100, It/sec 0.5, Tokens/sec 400, Peak mem 4.5 GB")
        points = job["loss_points"]
        self.assertEqual([p["step"] for p in points], [10, 20])
        self.assertEqual(points[0]["loss"], 2.345)
        self.assertEqual(points[0]["tps"], 456.789)

    def test_validation_losses_are_recorded_separately(self):
        job = {"iterations": 100, "progress": 0, "step": 0}
        self.server._apply_line(job, "Iter 200: Val loss 1.875, Val took 3.2s")
        self.assertEqual(job["val_points"][0], {"step": 200, "loss": 1.875, "t": job["val_points"][0]["t"]})
        self.assertNotIn("loss_points", job)

    def test_history_is_capped(self):
        job = {"iterations": 100000, "progress": 0, "step": 0}
        for step in range(1, self.server.POINT_CAP + 50):
            job["step"] = 0
            self.server._apply_line(job, "Iter %d: Train loss 1.0" % step)
        self.assertEqual(len(job["loss_points"]), self.server.POINT_CAP)
        self.assertEqual(job["loss_points"][-1]["step"], self.server.POINT_CAP + 49)


class BenchmarkListTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = importlib.import_module("server")
        from fastapi.testclient import TestClient
        cls.client = TestClient(cls.server.app)

    def test_lists_every_supported_benchmark_with_docker_flag(self):
        body = self.client.get("/api/benchmarks").json()
        ids = {item["id"] for item in body["benchmarks"]}
        for expected in ("mmlu", "mmlu_pro", "arc_easy", "winogrande", "truthfulqa_mc1", "gsm8k", "swebench_verified"):
            self.assertIn(expected, ids)
        docker = {item["id"] for item in body["benchmarks"] if item["needs_docker"]}
        self.assertEqual(docker, {"humaneval", "swebench_lite", "swebench_verified"})

    def test_evaluation_accepts_new_benchmarks_only_from_the_shared_list(self):
        bench = importlib.import_module("benchmark_eval")
        self.assertIn("mmlu_pro", bench.SUPPORTED_BENCHMARKS)
        self.assertEqual(set(bench.SUPPORTED_BENCHMARKS), set(bench.BENCHMARKS))


class AutoTrainValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = importlib.import_module("server")
        from fastapi.testclient import TestClient
        cls.client = TestClient(cls.server.app)

    def body(self, **overrides):
        train = {"model": "mlx-community/Qwen2.5-1.5B-Instruct-4bit", "dataset_id": "missing", "iterations": 5}
        train.update(overrides.pop("train", {}))
        return {"train": train, "benchmarks": overrides.get("benchmarks", ["arc_challenge"]), "max_samples": 20}

    def test_unknown_benchmark_is_rejected(self):
        resp = self.client.post("/api/autotrain", json=self.body(benchmarks=["not_a_benchmark"]))
        self.assertEqual(resp.status_code, 400)
        self.assertIn("not_a_benchmark", resp.json()["detail"])

    def test_empty_benchmark_list_is_rejected(self):
        resp = self.client.post("/api/autotrain", json=self.body(benchmarks=[]))
        self.assertEqual(resp.status_code, 400)

    def test_remote_compute_target_is_rejected(self):
        resp = self.client.post("/api/autotrain", json=self.body(train={"compute_target": "ssh_cuda"}))
        self.assertEqual(resp.status_code, 400)
        self.assertIn("This Mac", resp.json()["detail"])

    def test_swebench_without_docker_returns_dependency_prompt(self):
        not_ready = {"feature": "swebench", "ready": False, "missing": [{"id": "docker", "label": "Docker", "auto": False}]}
        with mock.patch.object(self.server.deps, "check", lambda feature: not_ready):
            resp = self.client.post("/api/autotrain", json=self.body(benchmarks=["swebench_verified"]))
        self.assertEqual(resp.status_code, 409)
        self.assertEqual(resp.json()["needs"]["feature"], "swebench")


class AutoTrainPipelineTests(unittest.TestCase):
    """_autotrain_watch runs after training: it must score each benchmark in order and record the results."""

    @classmethod
    def setUpClass(cls):
        cls.server = importlib.import_module("server")

    def setUp(self):
        self.run_id = "test-at-" + uuid.uuid4().hex[:8]
        self.run_dir = self.server.RUNS / self.run_id
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "run.json").write_text(json.dumps({"id": self.run_id, "model": "mlx-community/demo", "adapter_path": str(self.run_dir / "adapters")}), encoding="utf-8")
        with self.server.LOCK:
            self.server.JOBS[self.run_id] = {"id": self.run_id, "kind": "training", "status": "completed",
                                             "autotrain": {"stage": "training", "benchmarks": ["arc_challenge", "mmlu_pro"], "max_samples": 20, "results": []}}
        self.created = []

    def tearDown(self):
        with self.server.LOCK:
            self.server.JOBS.pop(self.run_id, None)
        shutil.rmtree(self.run_dir, ignore_errors=True)
        for eval_id in self.created:
            shutil.rmtree(self.server.EVALUATIONS / eval_id, ignore_errors=True)

    def fake_evaluation(self, request):
        eval_id = "test-ev-" + uuid.uuid4().hex[:8]
        self.created.append(eval_id)
        folder = self.server.EVALUATIONS / eval_id
        folder.mkdir(parents=True)
        (folder / "evaluation.json").write_text(json.dumps({"score": 61.5, "ci95_low": 55.0, "ci95_high": 67.2, "correct": 123, "total": 200, "errors": 0, "unparsed": 1}), encoding="utf-8")
        return {"id": eval_id}

    def test_completed_training_scores_every_benchmark(self):
        with mock.patch.object(self.server, "_wait_for", lambda job_id, poll=2.0: "completed"), \
                mock.patch.object(self.server, "create_evaluation", side_effect=lambda req: self.fake_evaluation(req)) as create:
            self.server._autotrain_watch(self.run_id)
        self.assertEqual(create.call_count, 2)
        requested = [call.args[0].benchmark for call in create.call_args_list]
        self.assertEqual(requested, ["arc_challenge", "mmlu_pro"])
        self.assertEqual(create.call_args_list[0].args[0].adapter_path, str(self.run_dir / "adapters"))
        with self.server.LOCK:
            pipeline = self.server.JOBS[self.run_id]["autotrain"]
        self.assertEqual(pipeline["stage"], "done")
        self.assertEqual([row["score"] for row in pipeline["results"]], [61.5, 61.5])
        self.assertEqual(pipeline["results"][0]["ci95_low"], 55.0)
        saved = json.loads((self.run_dir / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["autotrain"]["stage"], "done")

    def test_failed_training_runs_no_benchmarks(self):
        with mock.patch.object(self.server, "_wait_for", lambda job_id, poll=2.0: "failed"), \
                mock.patch.object(self.server, "create_evaluation") as create:
            self.server._autotrain_watch(self.run_id)
        create.assert_not_called()
        with self.server.LOCK:
            pipeline = self.server.JOBS[self.run_id]["autotrain"]
        self.assertEqual(pipeline["stage"], "stopped")
        self.assertIn("failed", pipeline["message"])

    def test_one_benchmark_error_does_not_stop_the_rest(self):
        from fastapi import HTTPException

        def flaky(request):
            if request.benchmark == "arc_challenge":
                raise HTTPException(503, "MLX is not ready.")
            return self.fake_evaluation(request)

        with mock.patch.object(self.server, "_wait_for", lambda job_id, poll=2.0: "completed"), \
                mock.patch.object(self.server, "create_evaluation", side_effect=flaky):
            self.server._autotrain_watch(self.run_id)
        with self.server.LOCK:
            results = self.server.JOBS[self.run_id]["autotrain"]["results"]
        self.assertEqual(results[0]["status"], "failed")
        self.assertIn("MLX is not ready", results[0]["error"])
        self.assertEqual(results[1]["score"], 61.5)


if __name__ == "__main__":
    unittest.main()

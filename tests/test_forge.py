"""Smoke tests for Forge that run without Apple silicon, MLX, or network access.

Run from the project root:  python3 -m unittest discover -s tests -v
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import os as _os, tempfile as _tempfile
if not _os.environ.get("FORGE_DATA_DIR"):  # never write test data into the real workspace
    import atexit as _atexit, shutil as _shutil
    _os.environ["FORGE_DATA_DIR"] = _tempfile.mkdtemp(prefix="forge-test-data-")
    _atexit.register(_shutil.rmtree, _os.environ["FORGE_DATA_DIR"], True)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ScorerTests(unittest.TestCase):
    """Answer normalisation used by the public benchmark scorer."""

    @classmethod
    def setUpClass(cls):
        cls.bench = load("bench_scoring")

    def test_choice_letter_on_last_line(self):
        self.assertEqual(self.bench.normalize_choice("Reasoning...\nB"), "B")

    def test_choice_with_answer_prefix(self):
        self.assertEqual(self.bench.normalize_choice("The answer is C."), "C")

    def test_choice_empty_output(self):
        self.assertEqual(self.bench.normalize_choice("no letter here 123"), "")

    def test_number_uses_hash_marker(self):
        self.assertEqual(self.bench.normalize_number("so 3 + 4 = 7\n#### 1,234"), "1234")

    def test_number_falls_back_to_last_number(self):
        self.assertEqual(self.bench.normalize_number("total is 42"), "42")


class ServerTests(unittest.TestCase):
    """Request validation in the FastAPI server (needs the server's dependencies)."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.server = load("server")
        except ImportError as exc:  # pragma: no cover - depends on local install
            raise unittest.SkipTest("server dependencies not installed: " + str(exc))

    def test_chat_stream_route_forwards_remote_deltas_and_completion(self):
        from fastapi.testclient import TestClient
        from unittest.mock import patch

        class FakeEngine:
            def generate_stream(self, *args, **kwargs):
                yield "Hello"
                yield " world"

        client=TestClient(self.server.app)
        with patch.object(self.server,"remote_engine",return_value=FakeEngine()):
            response=client.post("/api/chat/stream",json={
                "model":"test-model","message":"Hi","runtime":"ollama",
                "max_tokens":32,"temperature":0.0,"top_p":1.0,"repetition_penalty":1.0,
            })
        self.assertEqual(response.status_code,200,response.text)
        self.assertIn('"delta": "Hello"',response.text)
        self.assertIn('"delta": " world"',response.text)
        self.assertIn('"done": true',response.text)
        self.assertIn('"response": "Hello world"',response.text)

    def test_suite_comparison_pairs_each_benchmark(self):
        from fastapi.testclient import TestClient

        original_root = self.server.EVALUATIONS
        with _tempfile.TemporaryDirectory(prefix="forge-suite-compare-") as temp:
            root = Path(temp)
            self.server.EVALUATIONS = root

            def write_run(eval_id, model, second_correct):
                folder = root / eval_id
                predictions = folder / "predictions"
                predictions.mkdir(parents=True)
                record = {
                    "id": eval_id, "kind": "evaluation", "benchmark": "suite",
                    "benchmarks": [
                        {"benchmark": "boolq", "name": "BoolQ", "status": "completed", "score": 50.0},
                        {"benchmark": "humaneval", "name": "HumanEval", "status": "completed", "score": 50.0},
                    ],
                    "max_samples": 2, "model": model, "runtime": "mlx",
                }
                (folder / "evaluation.json").write_text(json.dumps(record), encoding="utf-8")
                boolq_rows = [
                    {"index": 0, "expected": "A", "correct": True},
                    {"index": 1, "expected": "B", "correct": False},
                ]
                code_rows = [
                    {"index": 0, "task_id": "task-1", "correct": True},
                    {"index": 1, "task_id": "task-2", "correct": False},
                ]
                if not second_correct:
                    boolq_rows[0]["correct"] = False
                    code_rows[0]["correct"] = False
                for name, rows in (("boolq", boolq_rows), ("humaneval", code_rows)):
                    with (predictions / (name + ".jsonl")).open("w", encoding="utf-8") as sink:
                        for row in rows:
                            sink.write(json.dumps(row) + "\n")

            try:
                write_run("baseline", "base-model", True)
                write_run("candidate", "fine-tuned-model", False)
                response = TestClient(self.server.app).get(
                    "/api/evaluations/compare?a=baseline&b=candidate"
                )
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()
                self.assertEqual(data["benchmark"], "suite")
                self.assertEqual(len(data["comparisons"]), 2)
                for item in data["comparisons"]:
                    self.assertEqual(item["status"], "compared")
                    self.assertEqual(item["comparison"]["paired_examples"], 2)
                    self.assertEqual(item["comparison"]["difference_points"], 50.0)
            finally:
                self.server.EVALUATIONS = original_root

    def test_run_and_export_controls_are_wired(self):
        html=Path(self.server.__file__).with_name("index.html").read_text(encoding="utf-8")
        self.assertIn('$("send").addEventListener("click",send)',html)
        self.assertIn('$("prompt").addEventListener("keydown"',html)
        self.assertIn('event.key==="Enter"&&!event.shiftKey',html)
        self.assertIn("No second generation was started.",html)
        self.assertIn('id="exportDestination"',html)
        self.assertIn('destination_path:exportFormat==="huggingface"?null:',html)
        self.assertIn('format:exportFormat,',html)
        self.assertIn('data-format="ternary_mlx"',html)
        self.assertIn('id="startTernaryMlxExport"',html)
        self.assertNotIn('id="modelDownloadActivity"',html)
        self.assertIn('<script src="/activity_center.js" defer></script>',html)
        activity=Path(self.server.__file__).with_name("activity_center.js").read_text(encoding="utf-8")
        self.assertIn('cards.id = "forgeActivityCards"',activity)
        self.assertIn('downloads.filter(function (item) { return item.status === "downloading"; })',activity)
        self.assertIn('id="notifReadBtn"',html)
        self.assertIn('model.cached?"Already downloaded',html)
        for field_id in ("exportDisplayName", "exportDescription", "exportAuthor", "exportVersion",
                         "exportLicense", "exportPipelineTag", "exportLanguages", "exportTags",
                         "exportWebsite", "exportSystemPrompt", "exportCardNotes"):
            self.assertIn('id="' + field_id + '"', html)
        self.assertIn('model_system_prompt:$("exportSystemPrompt").value', html)
        self.assertIn('id="evalCodeAck"', html)
        self.assertIn('not a secure sandbox', html)
        self.assertIn('id="evalCompareButton"', html)
        self.assertIn('data-benchmark="bigcodebench"', html)

    def test_export_request_model_metadata(self):
        req = self.server.ExportRequest(
            model="org/base-model",
            format="huggingface",
            model_name="Brand New Assistant",
            model_description="A specialized assistant.",
            model_author="Foundation",
            model_system_prompt="You are the assistant.",
            model_pipeline_tag="text-generation",
        )
        self.assertEqual(req.model_name, "Brand New Assistant")
        self.assertEqual(req.model_system_prompt, "You are the assistant.")
        self.assertEqual(req.model_pipeline_tag, "text-generation")

    def test_chat_rows_validate(self):
        kind, fields = self.server.validate_rows([{"messages": [{"role": "user", "content": "hi"}]}])
        self.assertEqual((kind, fields), ("chat", ["messages"]))

    def test_completion_rows_validate(self):
        kind, _ = self.server.validate_rows([{"prompt": "2+2", "completion": "4"}])
        self.assertEqual(kind, "completion")

    def test_bad_rows_are_rejected(self):
        with self.assertRaises(ValueError):
            self.server.validate_rows([{"messages": []}])
        with self.assertRaises(ValueError):
            self.server.validate_rows([])
        with self.assertRaisesRegex(ValueError, "text must not be empty"):
            self.server.validate_rows([{"text": "   "}])

    def test_ssh_host_rejects_option_injection(self):
        pattern = self.server.SSH_HOST_RE
        import re
        self.assertIsNotNone(re.fullmatch(pattern, "root@gpu.example.com"))
        self.assertIsNotNone(re.fullmatch(pattern, "my-gpu-alias"))
        self.assertIsNone(re.fullmatch(pattern, "-oProxyCommand"))
        self.assertIsNone(re.fullmatch(pattern, "-J"))


    def test_cpt_validation(self):
        v = self.server.validate_training_mode
        self.assertIsNone(v("sft", "chat", "local", "lora", 0.0001))
        self.assertIsNone(v("cpt", "text", "local", "lora", 0.0001))
        self.assertIsNone(v("cpt", "text", "local", "full", 0.00005))
        # CPT now converts chat, prompt/completion, and Q+A rows to plain text.
        self.assertIsNone(v("cpt", "chat", "local", "lora", 0.0001))
        self.assertIsNone(v("cpt", "completion", "local", "lora", 0.0001))
        self.assertIsNone(v("cpt", "qa", "local", "lora", 0.0001))
        self.assertIsNotNone(v("cpt", "text", "ssh_cuda", "lora", 0.0001))
        self.assertIsNotNone(v("cpt", "text", "local", "full", 0.0001))
        self.assertIsNotNone(v("bogus", "text", "local", "lora", 0.0001))
        self.assertIsNotNone(v("sft", "qa", "local", "lora", 0.0001))

    def test_cpt_converts_chat_completion_and_qa_rows(self):
        chat = {"messages": [{"role": "user", "content": "What is 2+2?"},
                               {"role": "assistant", "content": "4"}]}
        self.assertEqual(self.server.row_to_cpt_text(chat),
                         "User: What is 2+2?\n\nAssistant: 4")
        completion = {"prompt": "What is 2+2?", "completion": "4"}
        self.assertEqual(self.server.row_to_cpt_text(completion),
                         "What is 2+2?\n\n4")
        qa = {"user": "What is 2+2?", "assistant": "4"}
        self.assertEqual(self.server.row_to_cpt_text(qa),
                         "User: What is 2+2?\n\nAssistant: 4")
        self.assertEqual(self.server.row_to_cpt_text({"text": "  plain  "}), "plain")
        chunks = self.server.chunk_cpt_rows([chat, completion, qa], max_seq_length=2048)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(set(row) == {"text"} for row in chunks))
        self.assertIn("User: What is 2+2?", chunks[0]["text"])
        with self.assertRaisesRegex(ValueError, "text must not be empty"):
            self.server.row_to_cpt_text({"messages": []})

    def test_train_request_cpt_fields(self):
        req = self.server.TrainRequest(model="mlx-community/Qwen2.5-1.5B-4bit",
                                       dataset_id="abc123",
                                       training_mode="cpt", max_seq_length=32768)
        self.assertEqual(req.training_mode, "cpt")
        self.assertEqual(req.max_seq_length, 32768)
        default = self.server.TrainRequest(model="ml", dataset_id="abc123")
        self.assertEqual(default.training_mode, "sft")
        self.assertIsNone(default.max_seq_length)

    def test_context_window_options(self):
        from pydantic import ValidationError
        for value in self.server.CONTEXT_WINDOW_OPTIONS:
            req = self.server.TrainRequest(model="ml", dataset_id="abc123",
                                           max_seq_length=value)
            self.assertEqual(req.max_seq_length, value)
        self.assertEqual(self.server.CONTEXT_WINDOW_OPTIONS,
                         [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 200000, 500000, 1000000])
        for bad in (128, 100000, 0, -1, 1000001):
            with self.assertRaises(ValidationError):
                self.server.TrainRequest(model="ml", dataset_id="abc123",
                                         max_seq_length=bad)


    def test_cpt_text_stats(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "train.jsonl").write_text('{"text": "hello world, a longer document for pretraining"}\n{"text": "short"}\n')
            count, mean = self.server.cpt_text_stats(d)
            self.assertEqual(count, 2)
            self.assertGreater(mean, 20)
            self.assertIsNone(self.server.cpt_text_stats(Path(td) / "missing"))


    def test_cpt_chunks_long_documents_without_losing_words(self):
        source = " ".join(f"token{i}" for i in range(300))
        chunks = self.server.chunk_cpt_rows([{"text": source}], max_seq_length=128)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(row["text"]) <= 256 for row in chunks))
        self.assertEqual(" ".join(row["text"] for row in chunks).split(), source.split())

    def test_cpt_chunking_rejects_empty_text(self):
        with self.assertRaisesRegex(ValueError, "text must not be empty"):
            self.server.chunk_cpt_rows([{"text": "  "}], max_seq_length=2048)

    def test_split_rows(self):
        rows = [{"text": str(i)} for i in range(20)]
        train, valid = self.server.split_rows(rows, 0.2, 42)
        self.assertEqual(len(valid), 4)
        self.assertEqual(len(train), 16)
        self.assertEqual(len(set(r["text"] for r in train) & set(r["text"] for r in valid)), 0)
        # Deterministic: same seed, same split
        train2, valid2 = self.server.split_rows(rows, 0.2, 42)
        self.assertEqual([r["text"] for r in valid], [r["text"] for r in valid2])
        with self.assertRaises(ValueError):
            self.server.split_rows(rows[:5], 0.2, 1)

    def test_training_controls_validation(self):
        v = self.server.validate_training_controls
        self.assertIsNone(v(None, 0.0, "local"))
        self.assertIsNone(v(-1, 0.1, "local"))
        self.assertIsNone(v(16, 0.0, "local"))
        self.assertIsNotNone(v(0, 0.0, "local"))
        self.assertIsNotNone(v(200, 0.0, "local"))
        self.assertIsNotNone(v(None, 0.2, "ssh_cuda"))
        self.assertIsNotNone(v(None, 0.6, "local"))

    def test_train_request_new_fields(self):
        req = self.server.TrainRequest(model="ml", dataset_id="abc123", save_every=50,
                                       steps_per_report=20, seed=42, num_layers=16,
                                       grad_checkpoint=True, validation_fraction=0.1,
                                       steps_per_eval=100)
        self.assertEqual(req.save_every, 50)
        self.assertEqual(req.seed, 42)
        self.assertEqual(req.num_layers, 16)
        self.assertTrue(req.grad_checkpoint)
        self.assertEqual(req.validation_fraction, 0.1)
        default = self.server.TrainRequest(model="ml", dataset_id="abc123")
        self.assertIsNone(default.save_every)
        self.assertEqual(default.steps_per_report, 10)
        self.assertFalse(default.grad_checkpoint)
        self.assertEqual(default.validation_fraction, 0.0)

    def test_now_includes_date(self):
        self.assertRegex(self.server.now(), r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")

    def test_split_thinking(self):
        s = self.server.split_thinking
        self.assertEqual(s("Let me think. <think>2+2 is 4</think> The answer is 4."), ("2+2 is 4", "Let me think. The answer is 4."))
        self.assertEqual(s("<thinking>step one</thinking> Done."), ("step one", "Done."))
        self.assertEqual(s("<think>still reasoning"), ("still reasoning", ""))
        self.assertEqual(s("Plain answer, no thinking."), ("", "Plain answer, no thinking."))
        self.assertEqual(s(""), ("", ""))

    def test_think_stats(self):
        rows = [
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>a</think> 4"}]},
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "plain"}]},
            {"prompt": "q", "completion": "<think>b</think> <think>c</think> done"},
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>never closed"}]},
        ]
        stats = self.server.think_stats(rows)
        self.assertEqual(stats["think_rows"], 3)
        self.assertEqual(stats["think_blocks"], 3)
        self.assertEqual(stats["unclosed_think"], 1)

    def test_unclosed_think_rows_are_rejected(self):
        with self.assertRaises(ValueError):
            self.server.validate_rows([{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>oops"}]}])
        with self.assertRaises(ValueError):
            self.server.validate_rows([{"prompt": "q", "completion": "<think>oops"}])
        kind, _ = self.server.validate_rows([{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>ok</think> done"}]}])
        self.assertEqual(kind, "chat")

    def test_reasoning_training_validation(self):
        v = self.server.validate_reasoning_training
        self.assertIsNone(v("chat", {"think_rows": 5, "think_blocks": 5, "reasoning_rows": 5, "reasoning_answer_rows": 5}))
        self.assertIsNone(v("chat", {"reasoning_rows": 5, "reasoning_blocks": 5, "reasoning_answer_rows": 5}))
        self.assertIsNone(v("completion", {"reasoning_rows": 2, "reasoning_blocks": 2, "reasoning_answer_rows": 2}))
        self.assertIsNone(v("qa", {"reasoning_rows": 2, "reasoning_blocks": 2, "reasoning_answer_rows": 2}))
        self.assertIsNotNone(v("text", {"think_rows": 5, "think_blocks": 5, "reasoning_rows": 5, "reasoning_answer_rows": 5}))
        self.assertIsNotNone(v("chat", {"think_rows": 0, "think_blocks": 0, "reasoning_rows": 0, "reasoning_answer_rows": 0}))
        self.assertIsNotNone(v(None, {"think_rows": 5, "think_blocks": 5, "reasoning_rows": 5, "reasoning_answer_rows": 5}))
        self.assertIsNotNone(v("chat", {"reasoning_rows": 2, "think_rows": 1, "unclosed_think": 1}))

    def test_structured_reasoning_rows_validate(self):
        rows = [{"messages": [
            {"role": "assistant", "channel": "analysis", "content": "Check both cases."},
            {"role": "assistant", "channel": "final", "content": "The result is 8."},
        ]}]
        kind, _ = self.server.validate_rows(rows)
        self.assertEqual(kind, "chat")
        stats = self.server.think_stats(rows)
        self.assertEqual(stats["reasoning_rows"], 1)
        self.assertEqual(stats["think_rows"], 0)

    def test_train_and_chat_reasoning_controls(self):
        default = self.server.TrainRequest(model="ml", dataset_id="abc123")
        self.assertFalse(default.reasoning_training)
        self.assertEqual(default.reasoning_emphasis, "preserve")
        req = self.server.TrainRequest(model="ml", dataset_id="abc123",
                                       reasoning_training=True, reasoning_emphasis="ultra")
        self.assertTrue(req.reasoning_training)
        self.assertEqual(req.reasoning_emphasis, "ultra")
        chat = self.server.ChatRequest(model="ml", message="Solve this.", reasoning_effort="high")
        self.assertEqual(chat.reasoning_effort, "high")
        with self.assertRaises(Exception):
            self.server.ChatRequest(model="ml", message="Solve this.", reasoning_effort="maximum")




class ExportDestinationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=load("server")

    def test_all_export_formats_honor_their_destination(self):
        import tempfile
        from unittest.mock import patch

        server=self.server
        old_models,old_exports=server.MODELS,server.EXPORTS
        old_jobs=dict(server.JOBS)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            adapter=root/"training-run"/"adapters"
            adapter.mkdir(parents=True)
            (adapter.parent/"run.json").write_text(json.dumps({
                "model":"org/test-model","compute_target":"local"
            }))
            destination_root=root/"chosen-model-location"
            server.MODELS=root/"default-models"
            server.EXPORTS=root/"exports"
            server.MODELS.mkdir()
            server.EXPORTS.mkdir()
            server.JOBS.clear()
            launches=[]
            try:
                with patch.object(server,"cached_metal_status",return_value=(True,"Metal ready")):
                    with patch.object(server,"_local_adapter",return_value=adapter):
                        with patch.object(server,"_resolve_model_argument",side_effect=lambda value:value):
                            with patch.object(server,"start_job",side_effect=lambda *args,**kwargs:launches.append((args,kwargs))):
                                with patch.object(server.deps,"check",return_value={"ready":True}):
                                    results={}
                                    for export_format in ("mlx","gguf","ternary"):
                                        body=server.ExportRequest(
                                            model="org/test-model",adapter_path=str(adapter),
                                            format=export_format,output_name="custom-"+export_format,
                                            destination_path=str(destination_root),
                                        )
                                        result=server.export_model(body)
                                        results[export_format]=result
                                        self.assertEqual(result["format"],export_format)
                                        self.assertEqual(Path(result["output"]).parent,destination_root.resolve())
                                        self.assertEqual(len(launches),len(results))
                                        command=launches[-1][0][1]
                                        if export_format=="gguf":
                                            self.assertIn("--gguf-path",command)
                                            self.assertEqual(Path(command[command.index("--gguf-path")+1]),Path(result["output"]))
                                        else:
                                            self.assertIn("--save-path",command)
                                            self.assertEqual(Path(command[command.index("--save-path")+1]),Path(result["output"]))

                                    hf=server.export_model(server.ExportRequest(
                                        model="org/test-model",adapter_path=str(adapter),
                                        format="huggingface",output_name="hub-model",
                                        repo_id="foundation-ai/hub-model",
                                    ))
                                    self.assertEqual(hf["output"],"foundation-ai/hub-model")
                                    command=launches[-1][0][1]
                                    self.assertNotIn("--upload-repo",command)
                                    self.assertEqual(server.JOBS[hf["id"]]["repo_id"],"foundation-ai/hub-model")
                                    self.assertEqual(server.JOBS[hf["id"]]["model_metadata"]["name"],"hub-model")
                                    self.assertTrue(Path(server.JOBS[hf["id"]]["working_output"]).is_relative_to(server.EXPORTS))
            finally:
                server.JOBS.clear()
                server.JOBS.update(old_jobs)
                server.MODELS,server.EXPORTS=old_models,old_exports


class CacheTests(unittest.TestCase):
    """HF cache listing: models must not drop, corrupt, or appear unfinished."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.server = load("server")
        except ImportError as exc:
            raise unittest.SkipTest("server dependencies not installed: " + str(exc))

    def setUp(self):
        import os, tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self._hub = self._root / "hub"
        self._models = self._root / "forge-models"
        self._data = self._root / "forge-data"
        self._models.mkdir(); self._data.mkdir()
        self._old_env = dict(os.environ)
        os.environ["HF_HUB_CACHE"] = str(self._hub)
        os.environ.pop("HF_HOME", None)
        self._old_models = self.server.MODELS
        self._old_data = self.server.DATA
        self.server.MODELS = self._models
        self.server.DATA = self._data

    def tearDown(self):
        import os
        os.environ.clear(); os.environ.update(self._old_env)
        self.server.MODELS = self._old_models
        self.server.DATA = self._old_data
        self._tmp.cleanup()

    def _complete(self, dirname):
        d = self._hub / dirname / "snapshots" / "abc"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_bytes(b"weights")
        return d

    def test_decode_preserves_double_hyphen_and_single_segment(self):
        self.assertEqual(self.server.decode_hub_dir("models--org--model--v2"), "org/model--v2")
        self.assertEqual(self.server.decode_hub_dir("models--gpt2"), "gpt2")
        self.assertEqual(self.server.decode_hub_dir("models--mlx-community--Qwen2.5-1.5B"), "mlx-community/Qwen2.5-1.5B")

    def test_complete_listed_incomplete_not_and_hf_hub_cache_respected(self):
        self._complete("models--mlx-community--Qwen2.5-1.5B-Instruct-4bit")
        self._complete("models--org--model--v2")
        self._complete("models--gpt2")
        (self._hub / "models--org--incomplete-model" / "snapshots").mkdir(parents=True)
        config_only = self._hub / "models--org--config-only" / "snapshots" / "abc"
        config_only.mkdir(parents=True)
        (config_only / "config.json").write_text("{}")
        models = self.server.cached_models()
        self.assertIn("mlx-community/Qwen2.5-1.5B-Instruct-4bit", models)
        self.assertIn("org/model--v2", models)
        self.assertIn("gpt2", models)
        self.assertNotIn("org/incomplete-model", models)
        self.assertNotIn("org/config-only", models)
        self.assertNotIn("org/model/v2", models)

    def test_cleanup_removes_only_incomplete_and_respects_pins(self):
        self._complete("models--org--good-model")
        bad = self._hub / "models--org--bad-model" / "snapshots"
        bad.mkdir(parents=True)
        pinned_bad = self._hub / "models--org--pinned-bad" / "snapshots"
        pinned_bad.mkdir(parents=True)
        self.server.save_cache_pins({"org/pinned-bad"})
        result = self.server.cache_cleanup()
        self.assertEqual(result["removed"], ["org/bad-model"])
        self.assertFalse((self._hub / "models--org--bad-model").exists())
        self.assertTrue((self._hub / "models--org--good-model").exists())
        self.assertTrue((self._hub / "models--org--pinned-bad").exists())

    def test_delete_refuses_pinned_and_path_traversal(self):
        d = self._complete("models--org--good-model")
        self.server.save_cache_pins({"org/good-model"})
        with self.assertRaises(self.server.HTTPException):
            self.server.cache_delete(self.server.CacheAction(model_id="org/good-model"))
        self.assertTrue(d.parent.parent.exists())
        self.server.cache_unpin(self.server.CacheAction(model_id="org/good-model"))
        self.server.cache_delete(self.server.CacheAction(model_id="org/good-model"))
        self.assertFalse((self._hub / "models--org--good-model").exists())
        with self.assertRaises(self.server.HTTPException):
            self.server.cache_delete(self.server.CacheAction(model_id="../outside"))



    def test_cached_repo_id_resolves_to_existing_snapshot(self):
        snapshot=self._complete("models--org--cached-model")
        refs=snapshot.parent.parent/"refs"
        refs.mkdir(parents=True)
        (refs/"main").write_text("abc")
        self.assertEqual(self.server._resolve_model_argument("org/cached-model"),str(snapshot.resolve()))

    def test_cached_forge_model_resolves_to_local_folder(self):
        folder=self._models/"locally-exported"
        folder.mkdir()
        (folder/"config.json").write_text("{}")
        (folder/"weights.safetensors").write_bytes(b"weights")
        self.assertEqual(self.server._resolve_model_argument("locally-exported"),str(folder.resolve()))

    def test_sharded_snapshot_requires_every_indexed_weight_file(self):
        folder = self._complete("models--org--sharded") 
        (folder / "model.safetensors").unlink()
        index = {
            "metadata": {"total_size": 10},
            "weight_map": {
                "layer.0.weight": "model-00001-of-00002.safetensors",
                "layer.1.weight": "model-00002-of-00002.safetensors",
            },
        }
        (folder / "model.safetensors.index.json").write_text(json.dumps(index))
        (folder / "model-00001-of-00002.safetensors").write_bytes(b"part-1")
        self.assertFalse(self.server._local_model_dir_is_complete(folder))
        (folder / "model-00002-of-00002.safetensors").write_bytes(b"part-2")
        self.assertTrue(self.server._local_model_dir_is_complete(folder))

    def test_ministral3_is_detected_and_uses_verified_mlx_checkpoint(self):
        model = "mistralai/Ministral-3-3B-Base-2512"
        self.assertTrue(self.server._is_ministral3_model(model))
        self.assertTrue(self.server._is_ministral3_model("local-model", {"model_type": "mistral3"}))
        self.assertEqual(
            self.server._resolve_mlx_vlm_model(model),
            "mlx-community/Ministral-3-3B-Base-2512-bf16",
        )
        self.assertEqual(
            self.server._resolve_mlx_vlm_model("mlx-community/Ministral-3-3B-Base-2512-bf16"),
            "mlx-community/Ministral-3-3B-Base-2512-bf16",
        )


    def test_local_discovery_finds_nested_checkpoints_and_marks_gguf_inference_only(self):
        import os
        search_root = self._root / "external-models"
        mlx = search_root / "publisher" / "local-mlx"
        mlx.mkdir(parents=True)
        (mlx / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (mlx / "model.safetensors").write_bytes(b"mlx-weights")
        gguf = search_root / "gguf-model"
        gguf.mkdir()
        (gguf / "model.gguf").write_bytes(b"gguf-weights")
        partial = search_root / "partial"
        partial.mkdir()
        (partial / "config.json").write_text("{}")
        old_paths = os.environ.get("FORGE_MODEL_SEARCH_PATHS")
        os.environ["FORGE_MODEL_SEARCH_PATHS"] = str(search_root)
        try:
            found = self.server.discover_local_checkpoint_dirs()
        finally:
            if old_paths is None:
                os.environ.pop("FORGE_MODEL_SEARCH_PATHS", None)
            else:
                os.environ["FORGE_MODEL_SEARCH_PATHS"] = old_paths
        by_name = {item["name"]: item for item in found}
        self.assertIn("local-mlx", by_name)
        self.assertIn("gguf-model", by_name)
        self.assertNotIn("partial", by_name)
        self.assertIn("training", by_name["local-mlx"]["usable_for"])
        self.assertEqual(by_name["gguf-model"]["usable_for"], ["inference"])
        self.assertEqual(by_name["gguf-model"]["format"], "GGUF")


class DownloadTests(unittest.TestCase):
    """Model downloads with progress: validation, states, failure handling."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.server = load("server")
        except ImportError as exc:
            raise unittest.SkipTest("server dependencies not installed: " + str(exc))

    def setUp(self):
        self.server.DOWNLOADS.clear()
        self._orig_hook = self.server._snapshot_download_model
        self._orig_cached = self.server.cached_models

    def tearDown(self):
        self.server._snapshot_download_model = self._orig_hook
        self.server.cached_models = self._orig_cached
        self.server.DOWNLOADS.clear()

    def test_download_percent(self):
        self.assertEqual(self.server.download_percent(0, 100), 0)
        self.assertEqual(self.server.download_percent(50, 100), 50)
        self.assertEqual(self.server.download_percent(150, 100), 100)
        self.assertEqual(self.server.download_percent(10, None), 0)
        self.assertEqual(self.server.download_percent(0, 0), 0)

    def test_rejects_bad_model_ids(self):
        # "../evil" matches the org/name shape and is passed to the HF API
        # as a repo id (never a filesystem path), so it is not rejected
        # here; a nonexistent repo fails at download time instead.
        for bad in ("", "not-an-id", "org/", "/model", "org/model/extra"):
            with self.assertRaises(self.server.HTTPException):
                self.server.start_model_download(bad)

    def test_download_reports_progress_and_completes(self):
        import time
        seen = []

        def stub(repo_id, cb):
            cb(400, 1000, "model.safetensors")
            cb(1000, 1000, "config.json")
            seen.append(repo_id)
            return "/fake/cache"

        self.server._snapshot_download_model = stub
        self.server.cached_models = lambda: []
        state = self.server.start_model_download("org/good-model")
        # The stub returns immediately, so the thread may already have
        # finished by the time the start call returns.
        self.assertIn(state["status"], ("downloading", "complete"))
        for _ in range(100):
            time.sleep(0.05)
            if self.server.DOWNLOADS["org/good-model"]["status"] == "complete":
                break
        final = self.server.DOWNLOADS["org/good-model"]
        self.assertEqual(final["status"], "complete")
        self.assertEqual(final["percent"], 100)
        self.assertEqual(seen, ["org/good-model"])

    def test_duplicate_download_conflicts(self):
        import threading as _threading
        import time
        started = _threading.Event()
        release = _threading.Event()

        def stub(repo_id, cb):
            started.set()
            release.wait(timeout=5)
            return "/fake"

        self.server._snapshot_download_model = stub
        self.server.cached_models = lambda: []
        self.server.start_model_download("org/slow-model")
        self.assertTrue(started.wait(timeout=5))
        with self.assertRaises(self.server.HTTPException) as ctx:
            self.server.start_model_download("org/slow-model")
        self.assertEqual(ctx.exception.status_code, 409)
        release.set()
        for _ in range(100):
            time.sleep(0.05)
            if self.server.DOWNLOADS["org/slow-model"]["status"] != "downloading":
                break
        self.assertEqual(self.server.DOWNLOADS["org/slow-model"]["status"], "complete")

    def test_download_failure_records_error(self):
        import time

        def stub(repo_id, cb):
            raise RuntimeError("network unreachable")

        self.server._snapshot_download_model = stub
        self.server.cached_models = lambda: []
        self.server.start_model_download("org/broken-model")
        for _ in range(100):
            time.sleep(0.05)
            if self.server.DOWNLOADS["org/broken-model"]["status"] == "failed":
                break
        final = self.server.DOWNLOADS["org/broken-model"]
        self.assertEqual(final["status"], "failed")
        self.assertIn("network unreachable", final["error"])

    def test_cached_model_skips_download(self):
        called = []

        def stub(repo_id, cb):
            called.append(repo_id)
            return "/fake"

        self.server._snapshot_download_model = stub
        self.server.cached_models = lambda: ["org/cached-model"]
        state = self.server.start_model_download("org/cached-model")
        self.assertEqual(state["status"], "complete")
        self.assertEqual(called, [])

    def test_downloads_endpoint_lists_states(self):
        from fastapi.testclient import TestClient
        self.server.cached_models = lambda: []
        self.server._snapshot_download_model = lambda repo_id, cb: "/fake"
        self.server.start_model_download("org/api-model")
        client = TestClient(self.server.app)
        resp = client.get("/api/downloads")
        self.assertEqual(resp.status_code, 200)
        models = [d["model"] for d in resp.json()["downloads"]]
        self.assertIn("org/api-model", models)


class JobTimingTests(unittest.TestCase):
    """Elapsed/ETA estimates attached to active jobs."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.server = load("server")
        except ImportError as exc:
            raise unittest.SkipTest("server dependencies not installed: " + str(exc))

    def test_eta_from_progress_and_elapsed(self):
        now = 1700000000.0
        elapsed, eta = self.server._job_timing(
            {"progress": 50, "started_epoch": now - 60}, now_epoch=now)
        self.assertEqual(elapsed, 60)
        self.assertEqual(eta, 60)
        elapsed, eta = self.server._job_timing(
            {"progress": 25, "started_epoch": now - 30}, now_epoch=now)
        self.assertEqual(eta, 90)

    def test_eta_none_without_rate_or_start(self):
        now = 1700000000.0
        _, eta = self.server._job_timing({"progress": 0, "started_epoch": now - 60}, now_epoch=now)
        self.assertIsNone(eta)
        _, eta = self.server._job_timing({"progress": 100, "started_epoch": now - 60}, now_epoch=now)
        self.assertIsNone(eta)
        elapsed, eta = self.server._job_timing({"progress": 50}, now_epoch=now)
        self.assertIsNone(elapsed)
        self.assertIsNone(eta)

    def test_eta_parses_string_start_and_rejects_stale(self):
        import time as _time
        start_epoch = _time.mktime(_time.strptime("2026-10-31 12:00:00", "%Y-%m-%d %H:%M:%S"))
        elapsed, eta = self.server._job_timing(
            {"progress": 50, "started_at": "2026-10-31 12:00:00"},
            now_epoch=start_epoch + 90000)
        self.assertGreater(elapsed, 86400)
        self.assertIsNone(eta)
        import time as _time
        start = _time.strftime("%Y-%m-%d %H:%M:%S", _time.localtime(1700000000.0 - 120))
        elapsed, eta = self.server._job_timing(
            {"progress": 50, "started_at": start}, now_epoch=1700000000.0)
        self.assertEqual(elapsed, 120)
        self.assertEqual(eta, 120)

    def test_jobs_endpoint_includes_eta(self):
        import time
        from fastapi.testclient import TestClient
        job_id = "eta-test-job"
        try:
            self.server.JOBS[job_id] = {
                "id": job_id, "kind": "training", "status": "running",
                "model": "org/test-model", "progress": 50, "step": 10,
                "started_epoch": time.time() - 120,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            resp = TestClient(self.server.app).get("/api/jobs")
            self.assertEqual(resp.status_code, 200)
            found = [j for j in resp.json()["jobs"] if j["id"] == job_id]
            self.assertEqual(len(found), 1)
            self.assertGreaterEqual(found[0]["elapsed_seconds"], 110)
            self.assertGreaterEqual(found[0]["eta_seconds"], 100)
        finally:
            self.server.JOBS.pop(job_id, None)


class VisionTests(unittest.TestCase):
    """Vision dataset helpers, validation, and data preparation."""

    @classmethod
    def setUpClass(cls):
        cls.server = load("server")
        cls.engines = load("engines")

    def test_message_blocks(self):
        s = self.server
        msg = {"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                             {"type": "image_url", "image_url": {"url": "images/cat.jpg"}}]}
        self.assertEqual(s.message_text(msg), "What is this?")
        self.assertEqual(s.message_images(msg), ["images/cat.jpg"])
        self.assertEqual(s.row_images({"images": ["a.png"], "messages": [msg]}), ["a.png", "images/cat.jpg"])

    def test_vision_stats(self):
        rows = [
            {"messages": [{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "image", "image": "images/a.jpg"}]}, {"role": "assistant", "content": "a cat"}]},
            {"messages": [{"role": "user", "content": "plain"}, {"role": "assistant", "content": "ok"}]},
        ]
        stats = self.server.vision_stats(rows)
        self.assertEqual(stats, {"vision_rows": 1, "image_refs": 1, "url_images": 0, "local_images": 1})

    def test_vision_rows_validate(self):
        kind, _ = self.server.validate_rows([{"messages": [
            {"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}}]},
            {"role": "assistant", "content": "a cat"}]}])
        self.assertEqual(kind, "chat")
        with self.assertRaises(ValueError):
            self.server.validate_rows([{"messages": [{"role": "user", "content": [{"type": "video", "url": "x.mp4"}]}]}])
        with self.assertRaises(ValueError):
            self.server.validate_rows([{"messages": [{"role": "assistant", "content": [{"type": "image", "image": "x.jpg"}]}]}])

    def test_normalize_vision_row(self):
        row = {"messages": [{"role": "user", "content": [{"type": "text", "text": "Describe"}, {"type": "image_url", "image_url": {"url": "images/cat.jpg"}}]},
                            {"role": "assistant", "content": "A cat."}]}
        out = self.server.normalize_vision_row(row)
        self.assertEqual(out["messages"][0]["content"], "Describe")
        self.assertEqual(out["images"], ["images/cat.jpg"])

    def test_prepare_vision_data_local_and_rejections(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            dataset = base / "dataset"
            (dataset / "images").mkdir(parents=True)
            (dataset / "images" / "cat.jpg").write_bytes(b"\xff\xd8\xff\xe0fake")
            out = base / "run" / "data"
            rows = [{"messages": [{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "image", "image": "images/cat.jpg"}]}, {"role": "assistant", "content": "a"}]}]
            count, images = self.server.prepare_vision_data(rows, dataset, out, "train.jsonl")
            self.assertEqual((count, images), (1, 1))
            written = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
            self.assertEqual(written[0]["images"], ["images/cat.jpg"])
            self.assertTrue((out / "images" / "cat.jpg").exists())
            bad = [{"messages": [{"role": "user", "content": "q"}], "images": ["../escape.jpg"]}]
            with self.assertRaises(ValueError):
                self.server.prepare_vision_data(bad, dataset, out, "train.jsonl")
            missing = [{"messages": [{"role": "user", "content": "q"}], "images": ["images/nope.jpg"]}]
            with self.assertRaises(ValueError):
                self.server.prepare_vision_data(missing, dataset, out, "train.jsonl")

    def test_vision_chat_helpers(self):
        e = self.engines
        self.assertEqual(e.vision_user_content("hi", None), "hi")
        self.assertEqual(e.vision_user_content("hi", "data:image/png;base64,AAA"),
                         [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}])
        self.assertEqual(e.ollama_image_b64("data:image/png;base64,AAA"), ["AAA"])
        self.assertEqual(e.ollama_image_b64("https://example.com/cat.jpg"), [])
        engine = e.OpenAICompatible("http://localhost:8000", "m")
        msgs = engine._with_image([{"role": "user", "content": "hi"}], "data:image/png;base64,AAA")
        self.assertEqual(msgs[0]["content"][1]["type"], "image_url")


class BugCheckTests(unittest.TestCase):
    """Regression tests for the Oct 28 bug check."""

    @classmethod
    def setUpClass(cls):
        cls.server = load("server")

    def test_vision_basename_collision(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            dataset = base / "dataset"
            (dataset / "images" / "a").mkdir(parents=True)
            (dataset / "images" / "b").mkdir(parents=True)
            (dataset / "images" / "a" / "cat.jpg").write_bytes(b"first")
            (dataset / "images" / "b" / "cat.jpg").write_bytes(b"second")
            out = base / "run" / "data"
            rows = [{"messages": [{"role": "user", "content": "q"}], "images": ["images/a/cat.jpg", "images/b/cat.jpg"]}]
            self.server.prepare_vision_data(rows, dataset, out, "train.jsonl")
            self.assertEqual((out / "images" / "cat.jpg").read_bytes(), b"first")
            self.assertEqual((out / "images" / "cat-1.jpg").read_bytes(), b"second")
            written = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
            self.assertEqual(written[0]["images"], ["images/cat.jpg", "images/cat-1.jpg"])

    def test_normalize_keeps_duplicate_image_refs(self):
        row = {"messages": [{"role": "user", "content": [{"type": "text", "text": "compare"}, {"type": "image", "image": "images/a.jpg"}, {"type": "image", "image": "images/a.jpg"}]}]}
        self.assertEqual(self.server.normalize_vision_row(row)["images"], ["images/a.jpg", "images/a.jpg"])

    def test_zip_symlink_rejected(self):
        import io
        import zipfile
        from fastapi.testclient import TestClient
        client = TestClient(self.server.app)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            info = zipfile.ZipInfo("train.jsonl")
            z.writestr(info, '{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}')
            link = zipfile.ZipInfo("images/evil.png")
            link.external_attr = (0o120777 << 16)
            z.writestr(link, "images/cat.jpg")
        resp = client.post("/api/datasets", files={"file": ("evil.zip", buf.getvalue(), "application/zip")})
        self.assertEqual(resp.status_code, 422)

    def test_vision_local_unsupported_options_rejected(self):
        import io
        import zipfile
        import base64
        from fastapi.testclient import TestClient
        client = TestClient(self.server.app)
        png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("train.jsonl", '{"messages": [{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "image", "image": "images/dot.png"}]}, {"role": "assistant", "content": "a"}]}')
            z.writestr("images/dot.png", png)
        resp = client.post("/api/datasets", files={"file": ("vision.zip", buf.getvalue(), "application/zip")})
        self.assertEqual(resp.status_code, 200)
        ds = resp.json()["id"]
        try:
            # Vision training is explicitly opt-in. Verify the default-off guard,
            # then enable it so this test reaches the unsupported save-every check.
            disabled = client.post("/api/train", json={"model": "mlx-community/Qwen2-VL-2B-Instruct-4bit", "dataset_id": ds})
            self.assertEqual(disabled.status_code, 400)
            self.assertIn("Vision training is disabled", disabled.text)
            resp = client.post("/api/train", json={"model": "mlx-community/Qwen2-VL-2B-Instruct-4bit", "dataset_id": ds, "save_every": 10, "vision_training_enabled": True})
            self.assertEqual(resp.status_code, 400)
            self.assertIn("save every", resp.text)
        finally:
            import shutil
            shutil.rmtree(Path(self.server.DATASETS) / ds, ignore_errors=True)


class MultiDatasetTests(unittest.TestCase):
    """Multi-dataset training and streaming uploads."""

    @classmethod
    def setUpClass(cls):
        cls.server = load("server")

    def _upload(self, client, name, content, ctype="application/jsonl"):
        resp = client.post("/api/datasets", files={"file": (name, content, ctype)})
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()["id"]

    def test_multi_dataset_same_format_passes_format_check(self):
        from fastapi.testclient import TestClient
        client = TestClient(self.server.app)
        chat = '{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}'
        ids = [self._upload(client, "a.jsonl", (chat + "\n") * 3), self._upload(client, "b.jsonl", (chat + "\n") * 3)]
        try:
            resp = client.post("/api/train", json={"model": "mlx-community/Qwen2.5-1.5B-Instruct-4bit", "dataset_ids": ids})
            # On Linux the run stops at the Apple-silicon check, which proves
            # the multi-dataset format and combination checks passed.
            self.assertEqual(resp.status_code, 503, resp.text)
        finally:
            import shutil
            for did in ids:
                shutil.rmtree(Path(self.server.DATASETS) / did, ignore_errors=True)

    def test_context_window_endpoint_validation(self):
        from fastapi.testclient import TestClient
        client = TestClient(self.server.app)
        chat = '{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}'
        did = self._upload(client, "a.jsonl", (chat + "\n") * 3)
        try:
            resp = client.post("/api/train", json={"model": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
                                                  "dataset_id": did, "max_seq_length": 100000})
            self.assertEqual(resp.status_code, 422, resp.text)
            resp = client.post("/api/train", json={"model": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
                                                  "dataset_id": did, "max_seq_length": 131072})
            # On Linux the run stops at the Apple-silicon check, which proves
            # the offered context window passed validation.
            self.assertEqual(resp.status_code, 503, resp.text)
        finally:
            import shutil
            shutil.rmtree(Path(self.server.DATASETS) / did, ignore_errors=True)

    def test_multi_dataset_mixed_formats_rejected(self):
        from fastapi.testclient import TestClient
        client = TestClient(self.server.app)
        chat = '{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}'
        chat_id = self._upload(client, "a.jsonl", (chat + "\n") * 3)
        text_id = self._upload(client, "t.jsonl", '{"text": "a long document for pretraining purposes here"}\n' * 3)
        try:
            resp = client.post("/api/train", json={"model": "mlx-community/Qwen2.5-1.5B-Instruct-4bit", "dataset_ids": [chat_id, text_id]})
            self.assertEqual(resp.status_code, 400)
            self.assertIn("share one format", resp.text)
        finally:
            import shutil
            for did in (chat_id, text_id):
                shutil.rmtree(Path(self.server.DATASETS) / did, ignore_errors=True)

    def test_vision_pairs_resolve_per_dataset(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            d1, d2 = base / "d1", base / "d2"
            for d, content in ((d1, b"one"), (d2, b"two")):
                (d / "images").mkdir(parents=True)
                (d / "images" / "cat.jpg").write_bytes(content)
            out = base / "run" / "data"
            pairs = [({"messages": [{"role": "user", "content": "q"}], "images": ["images/cat.jpg"]}, d1),
                     ({"messages": [{"role": "user", "content": "q"}], "images": ["images/cat.jpg"]}, d2)]
            self.server.prepare_vision_data_pairs(pairs, out, "train.jsonl")
            self.assertEqual((out / "images" / "cat.jpg").read_bytes(), b"one")
            self.assertEqual((out / "images" / "cat-1.jpg").read_bytes(), b"two")

    def test_unicode_line_separator_row_uploads_and_trains(self):
        # Regression test for the MasterCode/giant upload failure: rows with
        # a literal U+2028 inside a string are valid JSON, but the old
        # upload and train paths used str.splitlines(), which splits on
        # U+2028 and shredded the row into an unterminated string.
        from fastapi.testclient import TestClient
        client = TestClient(self.server.app)
        row = json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "line one line two"}]}, ensure_ascii=False)
        self.assertIn(" ", row)
        did = self._upload(client, "sep.jsonl", (row + "\n").encode("utf-8"))
        try:
            resp = client.post("/api/train", json={"model": "mlx-community/Qwen2.5-1.5B-Instruct-4bit", "dataset_id": did})
            self.assertEqual(resp.status_code, 503, resp.text)
        finally:
            import shutil
            shutil.rmtree(Path(self.server.DATASETS) / did, ignore_errors=True)

    def test_streaming_upload_bad_row_rolls_back(self):
        from fastapi.testclient import TestClient
        client = TestClient(self.server.app)
        good = '{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}'
        before = {p.name for p in Path(self.server.DATASETS).iterdir()}
        resp = client.post("/api/datasets", files={"file": ("bad.jsonl", (good + "\n" + "{not json}\n").encode(), "application/jsonl")})
        self.assertEqual(resp.status_code, 422)
        after = {p.name for p in Path(self.server.DATASETS).iterdir()}
        self.assertEqual(before, after)

    def test_parquet_and_jsonl_hybrid_sft_streams_rows_with_and_without_think(self):
        import io
        import tempfile
        import pyarrow as pa
        import pyarrow.parquet as parquet
        from fastapi.testclient import TestClient

        client = TestClient(self.server.app)
        parquet_rows = [
            {"messages": [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "<think>Reason 1.</think>Answer 1."}]},
            {"messages": [{"role": "user", "content": "Q2"}, {"role": "assistant", "content": "Ordinary answer."}]},
            {"messages": [{"role": "user", "content": "Q3"}, {"role": "assistant", "content": "<THINKING>Reason 3.</THINKING>Answer 3."}]},
        ]
        stream = io.BytesIO()
        parquet.write_table(pa.Table.from_pylist(parquet_rows), stream)
        parquet_id = self._upload(client, "reasoning.parquet", stream.getvalue(), "application/octet-stream")
        jsonl_rows = [
            {"messages": [{"role": "user", "content": "Q4"}, {"role": "assistant", "content": "Another plain answer."}]},
            {"messages": [{"role": "user", "content": "Q5"}, {"role": "assistant", "content": "<think>Reason 5.</think>Answer 5."}]},
        ]
        jsonl_id = self._upload(client, "reasoning.jsonl",
            ("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in jsonl_rows)).encode("utf-8"))
        try:
            listed = client.get("/api/datasets").json()["datasets"]
            by_id = {item["id"]: item for item in listed}
            self.assertEqual(by_id[parquet_id]["format"], "chat")
            self.assertEqual(by_id[parquet_id]["file_format"], "PARQUET")
            self.assertEqual(by_id[jsonl_id]["format"], "chat")
            self.assertEqual(by_id[parquet_id]["think_rows"], 2)
            self.assertEqual(by_id[parquet_id]["think_blocks"], 2)
            self.assertEqual(by_id[jsonl_id]["think_rows"], 1)
            self.assertEqual(self.server.think_stats_for(Path(self.server.DATASETS) / parquet_id)["unclosed_think"], 0)

            request = self.server.TrainRequest(
                model="mlx-community/Qwen2.5-1.5B-Instruct-4bit",
                dataset_ids=[parquet_id, jsonl_id],
            )
            folders = [Path(self.server.DATASETS) / did for did in (parquet_id, jsonl_id)]
            plan = self.server.plan_training_data(request, folders, False)
            self.assertTrue(plan["stream_sft"])
            self.assertIsNone(plan["train"])
            self.assertEqual(plan["train_count"], 5)
            self.assertEqual(plan["reasoning_train_rows"], 3)

            with tempfile.TemporaryDirectory() as temp:
                output = Path(temp) / "run" / "data" / "train.jsonl"
                written = self.server.write_combined_jsonl_stream(
                    [folder / "train.jsonl" for folder in folders], output
                )
                self.assertEqual(written, 5)
                combined = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line]
                self.assertEqual(len(combined), 5)
                self.assertEqual(combined[0]["messages"][1]["content"], "<think>Reason 1.</think>Answer 1.")
                self.assertEqual(combined[1]["messages"][1]["content"], "Ordinary answer.")
                self.assertEqual(combined[-1]["messages"][1]["content"], "<think>Reason 5.</think>Answer 5.")
        finally:
            import shutil
            for did in (parquet_id, jsonl_id):
                shutil.rmtree(Path(self.server.DATASETS) / did, ignore_errors=True)

    def test_parquet_upload_rejects_unclosed_reasoning_with_row_context(self):
        import io
        import pyarrow as pa
        import pyarrow.parquet as parquet
        from fastapi.testclient import TestClient

        client = TestClient(self.server.app)
        stream = io.BytesIO()
        parquet.write_table(pa.Table.from_pylist([
            {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "<think>unfinished"}]},
        ]), stream)
        before = {path.name for path in Path(self.server.DATASETS).iterdir()}
        response = client.post("/api/datasets", files={
            "file": ("invalid.parquet", stream.getvalue(), "application/octet-stream")
        })
        self.assertEqual(response.status_code, 422, response.text)
        self.assertIn("unclosed or mismatched", response.text)
        self.assertEqual(before, {path.name for path in Path(self.server.DATASETS).iterdir()})

    def test_dataset_stats_use_metadata_without_loading_the_full_corpus(self):
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp:
            dataset = Path(temp)
            (dataset / "train.jsonl").write_text('{"text":"large corpus placeholder"}\n', encoding="utf-8")
            (dataset / "dataset.json").write_text(json.dumps({
                "format": "chat", "examples": 100000,
                "think_rows": 1250, "think_blocks": 1300, "unclosed_think": 0,
                "reasoning_rows": 1250, "reasoning_blocks": 1300, "reasoning_answer_rows": 1200,
                "vision_rows": 0, "image_refs": 0, "url_images": 0, "local_images": 0,
            }), encoding="utf-8")
            with patch.object(self.server, "read_dataset_rows", side_effect=AssertionError("must not load full corpus")):
                self.assertEqual(self.server.think_stats_for(dataset)["think_rows"], 1250)
                self.assertEqual(self.server.vision_stats_for(dataset)["vision_rows"], 0)
                self.assertEqual(self.server.dataset_format_for(dataset), "chat")
                self.assertEqual(self.server.dataset_example_count(dataset), 100000)

    def test_first_run_setup_is_not_injected_or_mounted(self):
        app_source = (ROOT / "forge_app.py").read_text(encoding="utf-8")
        self.assertNotIn('"setup.js"', app_source)
        self.assertNotIn("from setup_api import", app_source)
        self.assertNotIn("setup_router", app_source)
        self.assertNotIn("install_router", app_source)
        self.assertNotIn("avatar_router", app_source)

    def test_dataset_delete_endpoint_and_active_run_guard(self):
        from fastapi.testclient import TestClient
        client = TestClient(self.server.app)
        did = self._upload(client, "delete-me.jsonl",
            b'{"text":"a useful document for continued pretraining"}\n')
        job_id = "testactive001"
        try:
            with self.server.LOCK:
                self.server.JOBS[job_id] = {
                    "id": job_id, "kind": "training", "status": "running",
                    "dataset_id": did, "dataset_ids": [did],
                }
            blocked = client.delete("/api/datasets/" + did)
            self.assertEqual(blocked.status_code, 409)
            with self.server.LOCK:
                self.server.JOBS.pop(job_id, None)
            deleted = client.delete("/api/datasets/" + did)
            self.assertEqual(deleted.status_code, 200)
            self.assertEqual(deleted.json()["deleted"], did)
            self.assertEqual(client.delete("/api/datasets/" + did).status_code, 404)
        finally:
            with self.server.LOCK:
                self.server.JOBS.pop(job_id, None)
            import shutil
            shutil.rmtree(Path(self.server.DATASETS) / did, ignore_errors=True)



class EngineStreamTests(unittest.TestCase):
    """SSE / NDJSON delta parsing used by streaming chat (no network)."""

    @classmethod
    def setUpClass(cls):
        cls.engines = load("engines")

    def test_openai_stream_delta(self):
        e = self.engines
        self.assertEqual(e.openai_stream_delta('data: {"choices": [{"delta": {"content": "hi"}}]}'), "hi")
        self.assertEqual(e.openai_stream_delta("data: [DONE]"), None)
        self.assertEqual(e.openai_stream_delta(""), "")
        self.assertEqual(e.openai_stream_delta('data: {"choices": [{"delta": {}}]}'), "")

    def test_ollama_stream_delta(self):
        e = self.engines
        self.assertEqual(e.ollama_stream_delta('{"message": {"content": "hello"}}'), "hello")
        self.assertEqual(e.ollama_stream_delta('{"done": true}'), "")
        self.assertEqual(e.ollama_stream_delta("not json"), "")


if __name__ == "__main__":
    unittest.main()

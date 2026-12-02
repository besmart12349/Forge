"""Exact parameter-count tests: header counting, quantization, and run records.

Run from the project root:  python3 -m unittest discover -s tests -v
No Apple silicon, MLX, torch, or network access is needed: safetensors
files here are synthetic headers with dummy payload bytes.
"""
import importlib.util
import json
import os as _os
import struct
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

if not _os.environ.get("FORGE_DATA_DIR"):  # never write test data into the real workspace
    import atexit as _atexit
    import shutil as _shutil
    _os.environ["FORGE_DATA_DIR"] = tempfile.mkdtemp(prefix="forge-test-data-")
    _atexit.register(_shutil.rmtree, _os.environ["FORGE_DATA_DIR"], True)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2, "U32": 4, "I64": 8, "U8": 1}


def write_safetensors(path: Path, tensors: dict, offsets: dict | None = None) -> Path:
    """Write a safetensors file whose payload is zero bytes of the right size.

    ``tensors`` maps name -> (dtype, shape). ``offsets`` may override the
    data_offsets of named tensors (used to simulate tied weights sharing
    one storage range).
    """
    header = {}
    cursor = 0
    payload = bytearray()
    for name, (dtype, shape) in tensors.items():
        count = 1
        for dim in shape:
            count *= dim
        size = count * _ITEMSIZE[dtype]
        start, end = (offsets or {}).get(name, (cursor, cursor + size))
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, end]}
        if end > len(payload):
            payload.extend(b"\x00" * (end - len(payload)))
        cursor = max(cursor, end)
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(payload))
    return path


_QUANT_CONFIG = {"quantization": {"bits": 4, "group_size": 64}}


class FormatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pc = load("param_count")

    def test_exact_thousands_separators(self):
        self.assertEqual(self.pc.format_param_count(1544320000), "1,544,320,000")
        self.assertEqual(self.pc.format_param_count(1234), "1,234")
        self.assertEqual(self.pc.format_param_count(0), "0")

    def test_format_rejects_non_exact_inputs(self):
        with self.assertRaises(ValueError):
            self.pc.format_param_count(-1)
        with self.assertRaises(ValueError):
            self.pc.format_param_count(1.5)
        with self.assertRaises(ValueError):
            self.pc.format_param_count(True)


class SafetensorsCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pc = load("param_count")

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_plain_weights_sum_shapes(self):
        path = write_safetensors(self.dir / "model.safetensors", {
            "embed.weight": ("F16", [10, 8]),
            "lin.weight": ("F16", [8, 4]),
            "lin.bias": ("F16", [4]),
        })
        self.assertEqual(self.pc.count_safetensors_file(path), 80 + 32 + 4)

    def test_rotary_inv_freq_is_not_a_parameter(self):
        path = write_safetensors(self.dir / "model.safetensors", {
            "embed.weight": ("F16", [10, 8]),
            "model.rotary_emb.inv_freq": ("F32", [2]),
        })
        self.assertEqual(self.pc.count_safetensors_file(path), 80)

    def test_tied_weights_stored_once_count_once(self):
        path = write_safetensors(
            self.dir / "model.safetensors",
            {"embed.weight": ("F16", [4, 4]), "lm_head.weight": ("F16", [4, 4])},
            offsets={"embed.weight": (0, 32), "lm_head.weight": (0, 32)},
        )
        self.assertEqual(self.pc.count_safetensors_file(path), 16)

    def test_quantized_weight_unpacks_to_logical_shape(self):
        # 4-bit, group 64: packed [8, 16] -> logical [8, 128]; scales
        # [8, 2] confirm the width. Scales/biases are not parameters.
        path = write_safetensors(self.dir / "model.safetensors", {
            "l.weight": ("U32", [8, 16]),
            "l.weight.scales": ("F16", [8, 2]),
            "l.weight.biases": ("F16", [8, 2]),
            "emb.weight": ("F16", [10, 128]),
        })
        self.assertEqual(self.pc.count_safetensors_file(path, _QUANT_CONFIG), 1024 + 1280)

    def test_quantized_scales_without_weight_suffix(self):
        path = write_safetensors(self.dir / "model.safetensors", {
            "l.weight": ("U32", [8, 16]),
            "l.scales": ("F16", [8, 2]),
            "l.biases": ("F16", [8, 2]),
        })
        self.assertEqual(self.pc.count_safetensors_file(path, _QUANT_CONFIG), 1024)

    def test_quantized_without_config_fails_closed(self):
        path = write_safetensors(self.dir / "model.safetensors", {
            "l.weight": ("U32", [8, 16]),
            "l.weight.scales": ("F16", [8, 2]),
        })
        with self.assertRaisesRegex(ValueError, "quantization"):
            self.pc.count_safetensors_file(path)

    def test_quantized_scales_mismatch_fails_closed(self):
        # Scales say the logical width is 64 (1 group), packing says 128.
        path = write_safetensors(self.dir / "model.safetensors", {
            "l.weight": ("U32", [8, 16]),
            "l.weight.scales": ("F16", [8, 1]),
        })
        with self.assertRaisesRegex(ValueError, "disagrees"):
            self.pc.count_safetensors_file(path, _QUANT_CONFIG)

    def test_eight_bit_quantized_weight(self):
        config = {"quantization": {"bits": 8, "group_size": 64}}
        path = write_safetensors(self.dir / "model.safetensors", {
            "l.weight": ("U32", [4, 16]),  # 16 * 32/8 = 64 logical columns
            "l.weight.scales": ("F16", [4, 1]),
            "l.weight.biases": ("F16", [4, 1]),
        })
        self.assertEqual(self.pc.count_safetensors_file(path, config), 256)

    def test_malformed_and_truncated_headers_rejected(self):
        bad = self.dir / "bad.safetensors"
        bad.write_bytes(b"\x05\x00\x00\x00\x00\x00\x00\x00not-json")
        with self.assertRaises(ValueError):
            self.pc.count_safetensors_file(bad)
        truncated = self.dir / "trunc.safetensors"
        raw = json.dumps({"w": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}}).encode()
        truncated.write_bytes(struct.pack("<Q", len(raw)) + raw)  # no payload
        with self.assertRaisesRegex(ValueError, "truncated"):
            self.pc.count_safetensors_file(truncated)
        short = self.dir / "short.safetensors"
        short.write_bytes(b"\x01\x02")
        with self.assertRaises(ValueError):
            self.pc.count_safetensors_file(short)

    def test_sharded_model_counted_once_through_index(self):
        write_safetensors(self.dir / "model-00001-of-00002.safetensors", {
            "a.weight": ("F16", [4, 4]),
        })
        write_safetensors(self.dir / "model-00002-of-00002.safetensors", {
            "b.weight": ("F16", [4, 4]),
        })
        (self.dir / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"a.weight": "model-00001-of-00002.safetensors",
                           "b.weight": "model-00002-of-00002.safetensors"},
        }), encoding="utf-8")
        self.assertEqual(self.pc.count_safetensors_dir(self.dir), 32)

    def test_quantized_triplet_split_across_shards(self):
        # Weight in shard 1, scales in shard 2: counting must still
        # unpack the weight, not count its packed storage.
        write_safetensors(self.dir / "shard1.safetensors", {
            "l.weight": ("U32", [8, 16]),
        })
        write_safetensors(self.dir / "shard2.safetensors", {
            "l.weight.scales": ("F16", [8, 2]),
            "l.weight.biases": ("F16", [8, 2]),
        })
        (self.dir / "config.json").write_text(json.dumps(_QUANT_CONFIG), encoding="utf-8")
        self.assertEqual(self.pc.count_safetensors_dir(self.dir), 1024)

    def test_adapter_files_are_not_base_weights(self):
        write_safetensors(self.dir / "model.safetensors", {"a.weight": ("F16", [2, 2])})
        write_safetensors(self.dir / "adapters.safetensors", {"x": ("F16", [100, 100])})
        self.assertEqual(self.pc.count_safetensors_dir(self.dir), 4)

    def test_dir_without_safetensors_is_unknown(self):
        with self.assertRaisesRegex(ValueError, "No safetensors"):
            self.pc.count_safetensors_dir(self.dir)

    def test_adapter_count_uses_only_the_final_file(self):
        write_safetensors(self.dir / "adapters.safetensors", {
            "lora_a": ("F16", [16, 64]),
            "lora_b": ("F16", [64, 16]),
        })
        write_safetensors(self.dir / "0000100_adapters.safetensors", {"x": ("F16", [999, 999])})
        self.assertEqual(self.pc.count_adapter_dir(self.dir), 2048)

    def test_peft_adapter_file_counts(self):
        write_safetensors(self.dir / "adapter_model.safetensors", {
            "base_model.model.lora_A": ("F16", [16, 64]),
        })
        self.assertEqual(self.pc.count_adapter_dir(self.dir), 1024)

    def test_missing_adapter_is_unknown(self):
        with self.assertRaisesRegex(ValueError, "No adapter weights"):
            self.pc.count_adapter_dir(self.dir)


class CountModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pc = load("param_count")

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.hub = self.root / "hub"
        self.models = self.root / "models"
        self.hub.mkdir()
        self.models.mkdir()
        # Cached base model: org/tiny, one snapshot, plain weights.
        snap = self.hub / "models--org--tiny" / "snapshots" / "abc"
        snap.mkdir(parents=True)
        write_safetensors(snap / "model.safetensors", {"w": ("F16", [100, 10])})
        (snap / "config.json").write_text("{}", encoding="utf-8")
        self.adapter_dir = self.root / "adapters"
        self.adapter_dir.mkdir()
        write_safetensors(self.adapter_dir / "adapters.safetensors", {"a": ("F16", [50])})

    def tearDown(self):
        self._tmp.cleanup()

    def _count(self, fine_tune_type="lora", model="org/tiny"):
        return self.pc.count_model_parameters(model, self.adapter_dir, fine_tune_type, self.hub, self.models)

    def test_lora_total_is_base_plus_adapter(self):
        result = self._count()
        self.assertEqual((result["base_parameters"], result["adapter_parameters"], result["total_parameters"]), (1000, 50, 1050))
        self.assertIsNone(result["parameter_count_error"])
        self.assertIn("safetensors", result["parameter_count_source"])

    def test_full_total_is_base_only(self):
        result = self._count("full")
        self.assertEqual(result["total_parameters"], 1000)
        self.assertEqual(result["adapter_parameters"], 50)

    def test_uncached_base_is_an_explained_unknown(self):
        result = self._count(model="org/not-cached")
        self.assertIsNone(result["total_parameters"])
        self.assertIsNone(result["base_parameters"])
        self.assertEqual(result["adapter_parameters"], 50)
        self.assertIn("not cached", result["parameter_count_error"])

    def test_remote_sidecar_supplies_uncached_base(self):
        (self.adapter_dir / "parameter_count.json").write_text(json.dumps({
            "base_parameters": 2000, "adapter_parameters": 999, "total_parameters": 2999,
        }), encoding="utf-8")
        result = self._count(model="org/not-cached")
        # Adapter count comes from the file on this Mac, not the sidecar.
        self.assertEqual((result["base_parameters"], result["adapter_parameters"], result["total_parameters"]), (2000, 50, 2050))
        self.assertIsNone(result["parameter_count_error"])

    def test_invalid_remote_sidecar_is_ignored(self):
        (self.adapter_dir / "parameter_count.json").write_text("{not json", encoding="utf-8")
        result = self._count(model="org/not-cached")
        self.assertIsNone(result["total_parameters"])
        self.assertIsNotNone(result["parameter_count_error"])

    def test_local_path_model_resolves(self):
        local = self.root / "local-model"
        local.mkdir()
        write_safetensors(local / "model.safetensors", {"w": ("F16", [7, 3])})
        result = self._count(model=str(local))
        self.assertEqual(result["total_parameters"], 21 + 50)

    def test_count_summary_lines(self):
        self.assertEqual(
            self.pc.count_summary(self._count(), "lora"),
            "Model parameters: 1,050 (base 1,000 + adapter 50)")
        self.assertEqual(
            self.pc.count_summary(self._count("full"), "full"),
            "Model parameters: 1,000 (full fine-tune of a 1,000-parameter base model)")
        unknown = self._count(model="org/not-cached")
        self.assertTrue(self.pc.count_summary(unknown, "lora").startswith("Parameter count unavailable:"))


class RemoteWorkerCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worker = load("remote_train")

    def test_parameter_counts_split_trainable(self):
        class FakeParam:
            def __init__(self, count, grad):
                self._count = count
                self.requires_grad = grad

            def numel(self):
                return self._count

        class FakeModel:
            def parameters(self):
                return [FakeParam(100, False), FakeParam(7, True), FakeParam(3, True)]

        total, trainable = self.worker.parameter_counts(FakeModel())
        self.assertEqual((total, trainable), (110, 10))

    def test_write_parameter_count_file(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "adapters"
            counts = self.worker.write_parameter_count(str(out), 2000, 50)
            self.assertEqual(counts["total_parameters"], 2050)
            stored = json.loads((out / "parameter_count.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["base_parameters"], 2000)
            self.assertEqual(stored["adapter_parameters"], 50)

    def test_remote_training_log_reports_cumulative_input_tokens(self):
        import contextlib
        import io
        import types

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.TrainerCallback = object
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
            logger = self.worker.ForgeLog(10)

        state = types.SimpleNamespace(global_step=4, num_input_tokens_seen=1234)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            logger.callback.on_log(None, state, None, logs={"loss": 1.25})
        self.assertIn("Trained Tokens 1234", output.getvalue())

    def test_training_arguments_count_non_padding_tokens(self):
        import types

        captured = {}

        class FakeTrainingArguments:
            def __init__(self, include_num_input_tokens_seen="no", **kwargs):
                captured["include_num_input_tokens_seen"] = include_num_input_tokens_seen

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.TrainingArguments = FakeTrainingArguments
        args = types.SimpleNamespace(output_dir="/tmp/forge-run", iters=10, batch_size=2, learning_rate=0.001,
                                     save_every=None, seed=None)
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
            self.worker.training_arguments(args, bf16=False)
        self.assertEqual(captured["include_num_input_tokens_seen"], "non_padding")


class ServerFinalizeTests(unittest.TestCase):
    """The completion helper attaches counts to the job without changing status."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.server = load("server")
        except ImportError as exc:
            raise unittest.SkipTest("server dependencies not installed: " + str(exc))

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.hub = self.root / "hub"
        self.models = self.root / "models"
        self.hub.mkdir()
        self.models.mkdir()
        snap = self.hub / "models--org--tiny" / "snapshots" / "abc"
        snap.mkdir(parents=True)
        write_safetensors(snap / "model.safetensors", {"w": ("F16", [100, 10])})
        (snap / "config.json").write_text("{}", encoding="utf-8")
        self.adapter_dir = self.root / "adapters"
        self.adapter_dir.mkdir()
        write_safetensors(self.adapter_dir / "adapters.safetensors", {"a": ("F16", [50])})
        self._old_env = dict(_os.environ)
        _os.environ["HF_HUB_CACHE"] = str(self.hub)
        _os.environ.pop("HF_HOME", None)
        self._old_models = self.server.MODELS
        self.server.MODELS = self.models

    def tearDown(self):
        _os.environ.clear()
        _os.environ.update(self._old_env)
        self.server.MODELS = self._old_models
        self._tmp.cleanup()

    def test_completed_job_gets_exact_count_and_log_line(self):
        job = {"model": "org/tiny", "fine_tune_type": "lora", "status": "completed", "logs": []}
        self.server._finalize_training_parameter_count(job, self.adapter_dir)
        self.assertEqual(job["total_parameters"], 1050)
        self.assertEqual(job["base_parameters"], 1000)
        self.assertEqual(job["adapter_parameters"], 50)
        self.assertIsNone(job["parameter_count_error"])
        self.assertEqual(job["status"], "completed")
        self.assertIn("Model parameters: 1,050", job["logs"][-1]["text"])

    def test_start_job_persists_parameter_count_on_completion(self):
        import time
        job_id = "paramcount01"
        run_dir = Path(self.server.RUNS) / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run.json").write_text(json.dumps({
            "id": job_id, "model": "org/tiny", "fine_tune_type": "lora",
            "adapter_path": str(self.adapter_dir), "status": "queued",
        }), encoding="utf-8")
        self.server.JOBS[job_id] = {
            "id": job_id, "kind": "training", "model": "org/tiny",
            "fine_tune_type": "lora", "adapter_path": str(self.adapter_dir),
            "status": "queued", "progress": 0, "step": 0, "loss": None, "logs": [],
        }
        try:
            self.server.start_job(job_id, [sys.executable, "-c", "print('Iter 5: Train loss 1.0, Trained Tokens 1,234')"])
            deadline = time.time() + 10
            while time.time() < deadline and self.server.JOBS[job_id]["status"] not in {"completed", "failed"}:
                time.sleep(0.05)
            job = self.server.JOBS[job_id]
            self.assertEqual(job["status"], "completed")
            self.assertEqual(job["total_parameters"], 1050)
            self.assertEqual(job["trained_tokens"], 1234)
            record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(record["total_parameters"], 1050)
            self.assertEqual(record["base_parameters"], 1000)
            self.assertEqual(record["adapter_parameters"], 50)
            self.assertEqual(record["trained_tokens"], 1234)
            self.assertTrue(any("Model parameters: 1,050" in row["text"] for row in job["logs"]))
        finally:
            self.server.JOBS.pop(job_id, None)

    def test_unknown_count_leaves_status_and_explains(self):
        job = {"model": "org/not-cached", "fine_tune_type": "lora", "status": "completed", "logs": []}
        empty = self.root / "empty-adapters"
        empty.mkdir()
        self.server._finalize_training_parameter_count(job, empty)
        self.assertIsNone(job["total_parameters"])
        self.assertIsNotNone(job["parameter_count_error"])
        self.assertEqual(job["status"], "completed")
        self.assertIn("Parameter count unavailable", job["logs"][-1]["text"])


if __name__ == "__main__":
    unittest.main()

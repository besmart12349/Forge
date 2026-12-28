"""Tests for FMT (Full Model Training): validation, publishing, and kernel checks. No MLX needed.

Run from the project root:  python3 -m unittest discover -s tests -v
"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

if not os.environ.get("FORGE_DATA_DIR"):  # never write test data into the real workspace
    import atexit, shutil
    os.environ["FORGE_DATA_DIR"] = tempfile.mkdtemp(prefix="forge-test-data-")
    atexit.register(shutil.rmtree, os.environ["FORGE_DATA_DIR"], True)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fmt_init  # stdlib-only at import time
import server  # noqa: E402


def write_safetensors(path, names):
    """Write a valid safetensors file (header only, zero-size tensors) for the given tensor names."""
    header = {name: {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]} for name in names}
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(len(raw).to_bytes(8, "little") + raw)


def mlx_available() -> bool:
    return importlib.util.find_spec("mlx") is not None


class ValidateFromScratchTests(unittest.TestCase):
    def test_fmt_accepts_learning_rate_above_pretrained_cap(self):
        error = server.validate_training_mode("cpt", "text", "local", "full", 0.0003, from_scratch=True)
        self.assertIsNone(error)

    def test_fmt_rejects_learning_rate_above_its_ceiling(self):
        error = server.validate_training_mode("cpt", "text", "local", "full", 0.02, from_scratch=True)
        self.assertIn("0.01", error)

    def test_pretrained_full_cpt_keeps_low_cap(self):
        error = server.validate_training_mode("cpt", "text", "local", "full", 0.0003)
        self.assertIn("0.00005", error)

    def test_fmt_is_local_only(self):
        error = server.validate_training_mode("cpt", "text", "ssh_cuda", "full", 0.0003, from_scratch=True)
        self.assertIsNotNone(error)

    def test_train_request_defaults_to_pretrained_path(self):
        self.assertFalse(server.TrainRequest(model="kernel/model").from_scratch)


class PublishFmtModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fmt-publish-"))
        self.scratch = self.tmp / "scratch_model"
        self.scratch.mkdir()
        (self.scratch / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
        (self.scratch / "tokenizer.json").write_text("{}", encoding="utf-8")
        (self.scratch / "unrelated.bin").write_bytes(b"x")
        self.run_dir = self.tmp / "run"
        self.adapters = self.run_dir / "adapters"
        self.adapters.mkdir(parents=True)
        write_safetensors(self.adapters / "adapters.safetensors", ["model.embed_tokens.weight", "model.norm.weight"])
        write_safetensors(self.scratch / "model.safetensors", ["model.embed_tokens.weight", "model.norm.weight"])

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_publishes_config_tokenizer_and_weights(self):
        job = {"scratch_model_path": str(self.scratch), "logs": []}
        server._finalize_fmt_model(job, self.adapters)
        model = self.run_dir / "model"
        self.assertTrue((model / "model.safetensors").is_file())
        self.assertTrue((model / "config.json").is_file())
        self.assertTrue((model / "tokenizer.json").is_file())
        self.assertFalse((model / "unrelated.bin").exists())
        self.assertEqual(job["fmt_model_path"], str(model))

    def test_partial_weights_are_not_published(self):
        write_safetensors(self.adapters / "adapters.safetensors", ["model.embed_tokens.weight"])
        job = {"scratch_model_path": str(self.scratch), "logs": []}
        server._finalize_fmt_model(job, self.adapters)
        self.assertNotIn("fmt_model_path", job)
        self.assertIn("do not match", job["logs"][-1]["text"])
        self.assertFalse((self.run_dir / "model" / "model.safetensors").exists())

    def test_missing_weights_are_logged_not_raised(self):
        (self.adapters / "adapters.safetensors").unlink()
        job = {"scratch_model_path": str(self.scratch), "logs": []}
        server._finalize_fmt_model(job, self.adapters)
        self.assertNotIn("fmt_model_path", job)
        self.assertIn("Could not publish", job["logs"][-1]["text"])


class KernelCheckTests(unittest.TestCase):
    def test_kernel_without_tokenizer_is_rejected_before_mlx_loads(self):
        kernel = Path(tempfile.mkdtemp(prefix="fmt-kernel-"))
        try:
            (kernel / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no tokenizer"):
                fmt_init.build(str(kernel), kernel / "out")
            self.assertFalse((kernel / "out").exists())
        finally:
            import shutil
            shutil.rmtree(kernel, ignore_errors=True)

    def test_kernel_without_model_type_is_rejected(self):
        kernel = Path(tempfile.mkdtemp(prefix="fmt-kernel-"))
        try:
            (kernel / "config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model_type"):
                fmt_init.build(str(kernel), kernel / "out")
        finally:
            import shutil
            shutil.rmtree(kernel, ignore_errors=True)

    def test_support_files_never_include_weights(self):
        for name in fmt_init.MODEL_SUPPORT_FILES:
            self.assertFalse(name.endswith((".safetensors", ".bin", ".npz", ".gguf")), name)

    @unittest.skipUnless(mlx_available(), "needs MLX (Apple silicon)")
    def test_build_creates_float_scratch_model_without_quantization(self):
        kernel = Path(tempfile.mkdtemp(prefix="fmt-kernel-"))
        out = Path(tempfile.mkdtemp(prefix="fmt-out-")) / "scratch"
        try:
            config = {"model_type": "llama", "hidden_size": 32, "num_hidden_layers": 1,
                      "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 4,
                      "rms_norm_eps": 1e-5, "vocab_size": 64, "head_dim": 8,
                      "quantization": {"group_size": 64, "bits": 4}}
            (kernel / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (kernel / "tokenizer.json").write_text("{}", encoding="utf-8")
            parameters = fmt_init.build(str(kernel), out, seed=1)
            self.assertGreater(parameters, 0)
            written = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertNotIn("quantization", written)
            self.assertTrue((out / "model.safetensors").is_file())
        finally:
            import shutil
            shutil.rmtree(kernel, ignore_errors=True)
            shutil.rmtree(out.parent, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()


class FmtFailureCleanupTests(unittest.TestCase):
    """A failed FMT build must not leave a folder that blocks the retry. Uses fake MLX modules."""

    def test_failed_build_removes_partial_output_so_retry_works(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            kernel = Path(tmp) / "kernel"
            kernel.mkdir()
            (kernel / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            (kernel / "tokenizer.json").write_text("{}", encoding="utf-8")
            output = Path(tmp) / "scratch"
            fake_mlx = mock.MagicMock()
            modules = {"mlx": fake_mlx, "mlx.core": fake_mlx.core, "mlx.utils": fake_mlx.utils}
            with mock.patch.dict(sys.modules, modules), \
                 mock.patch.object(fmt_init, "initialise", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    fmt_init.build(str(kernel), output)
                self.assertFalse(output.exists())
                # A retry reaches the real failure again, not FileExistsError.
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    fmt_init.build(str(kernel), output)

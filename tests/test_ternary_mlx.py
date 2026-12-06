from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ternary_mlx import export_ternary_mlx_directory, verify_ternary_mlx_directory
from ternary_mlx_export import parse_args as parse_adapter_export_args


class FakeReader:
    def __init__(self, tensors):
        self.tensors = tensors

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def keys(self):
        return list(self.tensors)

    def get_tensor(self, key):
        return self.tensors[key].copy()


class TernaryMlxExportTests(unittest.TestCase):
    def test_adapter_cli_accepts_both_vision_preservation_flags(self):
        base_args = ["--model", "example/model", "--adapter-path", "adapters", "--working-path", "/tmp/work", "--save-path", "/tmp/out"]
        self.assertTrue(parse_adapter_export_args(base_args + ["--preserve-vision"]).preserve_vision)
        self.assertFalse(parse_adapter_export_args(base_args + ["--no-preserve-vision"]).preserve_vision)

    def test_exports_standard_indexed_safetensors_with_ternary_values(self):
        source_tensors = {
            "model.layers.0.self_attn.q_proj.weight": np.linspace(-1.5, 1.5, 128, dtype=np.float32).reshape(2, 64),
            "model.embed_tokens.weight": np.arange(16, dtype=np.float32).reshape(4, 4),
            "model.norm.weight": np.ones(4, dtype=np.float32),
        }
        saved_tensors = {}
        safetensors_module = types.ModuleType("safetensors")
        safetensors_module.__path__ = []

        def fake_safe_open(path, framework=None):
            key = str(path)
            if key in saved_tensors:
                return FakeReader(saved_tensors[key])
            if Path(key).name.startswith("model") and saved_tensors:
                return FakeReader(next(reversed(saved_tensors.values())))
            return FakeReader(source_tensors)

        def fake_save_file(tensors, path, metadata=None):
            self.assertEqual(metadata, {"format": "mlx"})
            saved_tensors[str(path)] = {key: np.asarray(value).copy() for key, value in tensors.items()}
            Path(path).write_bytes(b"fake safetensors shard")

        numpy_module = types.ModuleType("safetensors.numpy")
        numpy_module.save_file = fake_save_file
        safetensors_module.safe_open = fake_safe_open

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            destination = root / "ternary-mlx"
            source.mkdir()
            (source / "model.safetensors").write_bytes(b"fake input shard")
            (source / "config.json").write_text(json.dumps({"model_type": "test"}), encoding="utf-8")
            (source / "tokenizer_config.json").write_text("{}", encoding="utf-8")

            with patch.dict(sys.modules, {
                "safetensors": safetensors_module,
                "safetensors.numpy": numpy_module,
            }):
                report = export_ternary_mlx_directory(
                    source,
                    destination,
                    group_size=64,
                    threshold_mode="auto",
                    shard_bytes=16 * 1024 * 1024,
                )
                verification = verify_ternary_mlx_directory(destination)

            self.assertTrue(verification["valid"])
            self.assertEqual(verification["compatibility"], "stock-mlx-lm")
            self.assertEqual(report["quantized_matrices"], 1)
            self.assertEqual(report["quantized_parameters"], 128)
            self.assertTrue((destination / "model.safetensors.index.json").is_file())
            self.assertTrue((destination / "tokenizer_config.json").is_file())

            index = json.loads((destination / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertIn("model.layers.0.self_attn.q_proj.weight", index["weight_map"])
            self.assertIn("model.embed_tokens.weight", index["weight_map"])
            weights = next(iter(saved_tensors.values()))
            quantized = weights["model.layers.0.self_attn.q_proj.weight"]
            self.assertTrue(np.isfinite(quantized).all())
            self.assertEqual(weights["model.embed_tokens.weight"].dtype, np.dtype(np.float32))

    def test_real_bfloat16_safetensors_export_and_verification(self):
        try:
            import ml_dtypes
            from safetensors import safe_open
            from safetensors.numpy import save_file
        except ImportError as exc:
            self.skipTest("safetensors and ml-dtypes are required for the BF16 reader test: " + str(exc))

        weights = {
            "model.layers.0.self_attn.q_proj.weight": np.linspace(
                -1.0, 1.0, 128, dtype=np.float32
            ).reshape(2, 64).astype(ml_dtypes.bfloat16),
            "model.norm.weight": np.ones(4, dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            destination = root / "ternary-mlx"
            source.mkdir()
            save_file(weights, str(source / "model.safetensors"), metadata={"format": "mlx"})
            (source / "config.json").write_text(
                json.dumps({"model_type": "test", "torch_dtype": "bfloat16"}),
                encoding="utf-8",
            )

            report = export_ternary_mlx_directory(source, destination, group_size=64)
            verification = verify_ternary_mlx_directory(destination)
            self.assertTrue(verification["valid"])
            self.assertEqual(report["quantized_parameters"], 128)

            output_shard = destination / "model.safetensors"
            with safe_open(str(output_shard), framework="np") as reader:
                exported = reader.get_tensor("model.layers.0.self_attn.q_proj.weight")
            self.assertIn("bfloat16", str(exported.dtype))
            self.assertEqual(exported.shape, (2, 64))

    def test_rejects_source_that_still_declares_mlx_quantization(self):
        safetensors_module = types.ModuleType("safetensors")
        safetensors_module.__path__ = []
        numpy_module = types.ModuleType("safetensors.numpy")
        numpy_module.save_file = lambda tensors, path: None
        safetensors_module.safe_open = lambda path, framework=None: FakeReader({})
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source"
            destination = Path(temp) / "output"
            source.mkdir()
            (source / "config.json").write_text(
                json.dumps({"model_type": "test", "quantization": {"bits": 4, "group_size": 64}}),
                encoding="utf-8",
            )
            (source / "model.safetensors").write_bytes(b"fake")
            with patch.dict(sys.modules, {
                "safetensors": safetensors_module,
                "safetensors.numpy": numpy_module,
            }):
                with self.assertRaisesRegex(ValueError, "still quantized"):
                    export_ternary_mlx_directory(source, destination, group_size=64)


if __name__ == "__main__":
    unittest.main()

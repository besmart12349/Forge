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


class TernaryMlxExportTests(unittest.TestCase):
    def _fake_mlx(self, source_path, source_tensors):
        saved_shards = []
        mlx_module = types.ModuleType("mlx")
        mlx_module.__path__ = []
        mx = types.ModuleType("mlx.core")
        mx.float32 = np.float32

        def load(path):
            if Path(path).resolve() == Path(source_path).resolve():
                return {key: np.asarray(value).copy() for key, value in source_tensors.items()}
            if not saved_shards:
                raise AssertionError("MLX verifier loaded an output shard before it was saved.")
            return {key: value.copy() for key, value in saved_shards[-1]["arrays"].items()}

        def save_safetensors(path, arrays, metadata=None):
            self.assertEqual(metadata, {"format": "mlx"})
            copied = {key: np.asarray(value).copy() for key, value in arrays.items()}
            saved_shards.append({"path": str(path), "arrays": copied})
            Path(path).write_bytes(b"mock MLX Safetensors")

        mx.load = load
        mx.save_safetensors = save_safetensors
        mx.array = lambda value: np.asarray(value)
        return mlx_module, mx, saved_shards

    def test_adapter_cli_accepts_both_vision_preservation_flags(self):
        base_args = [
            "--model", "example/model", "--adapter-path", "adapters",
            "--working-path", "/tmp/work", "--save-path", "/tmp/out",
        ]
        self.assertTrue(parse_adapter_export_args(base_args + ["--preserve-vision"]).preserve_vision)
        self.assertFalse(parse_adapter_export_args(base_args + ["--no-preserve-vision"]).preserve_vision)

    def test_exports_standard_indexed_safetensors_with_ternary_values(self):
        source_tensors = {
            "model.layers.0.self_attn.q_proj.weight": np.linspace(-1.5, 1.5, 128, dtype=np.float32).reshape(2, 64),
            "model.embed_tokens.weight": np.arange(16, dtype=np.float32).reshape(4, 4),
            "model.norm.weight": np.ones(4, dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            destination = root / "ternary-mlx"
            source.mkdir()
            source_shard = source / "model.safetensors"
            source_shard.write_bytes(b"mock input")
            (source / "config.json").write_text(json.dumps({"model_type": "test"}), encoding="utf-8")
            (source / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            mlx_module, mx, saved = self._fake_mlx(source_shard, source_tensors)

            with patch.dict(sys.modules, {"mlx": mlx_module, "mlx.core": mx}):
                report = export_ternary_mlx_directory(
                    source, destination, group_size=64, threshold_mode="auto",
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
            self.assertEqual(set(index["weight_map"]), set(source_tensors))
            weights = saved[0]["arrays"]
            quantized = weights["model.layers.0.self_attn.q_proj.weight"]
            self.assertTrue(np.isfinite(quantized).all())
            self.assertEqual(weights["model.embed_tokens.weight"].dtype, np.dtype(np.float32))
            self.assertEqual((destination / "model.safetensors").read_bytes(), b"mock MLX Safetensors")

    def test_native_mlx_bfloat16_export_and_verification(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX is available only in the Apple-silicon runtime")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            destination = root / "ternary-mlx"
            source.mkdir()
            source_weights = {
                "model.layers.0.self_attn.q_proj.weight": mx.array(
                    np.linspace(-1.0, 1.0, 128, dtype=np.float32).reshape(2, 64)
                ).astype(mx.bfloat16),
                "model.norm.weight": mx.ones((4,), dtype=mx.bfloat16),
            }
            mx.save_safetensors(
                str(source / "model.safetensors"),
                source_weights,
                metadata={"format": "mlx"},
            )
            (source / "config.json").write_text(
                json.dumps({"model_type": "test", "torch_dtype": "bfloat16"}),
                encoding="utf-8",
            )
            report = export_ternary_mlx_directory(source, destination, group_size=64)
            verification = verify_ternary_mlx_directory(destination)
            self.assertTrue(verification["valid"])
            self.assertEqual(report["quantized_parameters"], 128)
            exported = mx.load(str(destination / "model.safetensors"))
            self.assertEqual(exported["model.layers.0.self_attn.q_proj.weight"].dtype, mx.bfloat16)

    def test_rejects_source_that_still_declares_mlx_quantization(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source"
            destination = Path(temp) / "output"
            source.mkdir()
            (source / "config.json").write_text(
                json.dumps({"model_type": "test", "quantization": {"bits": 4, "group_size": 64}}),
                encoding="utf-8",
            )
            (source / "model.safetensors").write_bytes(b"mock")
            with self.assertRaisesRegex(ValueError, "still quantized"):
                export_ternary_mlx_directory(source, destination, group_size=64)


if __name__ == "__main__":
    unittest.main()

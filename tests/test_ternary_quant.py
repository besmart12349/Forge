"""Tests for Forge's packed ternary representation and layer selection."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ternary_quant import (
    dequantize_weight,
    pack_ternary_codes,
    quantize_weight,
    should_quantize_weight,
    unpack_ternary_codes,
    quantize_model_directory,
    verify_ternary_artifact,
)


class TernaryPackingTests(unittest.TestCase):
    def test_round_trip_codes(self):
        codes = np.array([0, 1, 2, 2, 0, 1, 1, 2, 0], dtype=np.uint8)
        packed = pack_ternary_codes(codes)
        np.testing.assert_array_equal(unpack_ternary_codes(packed, len(codes)), codes)

    def test_reserved_code_is_rejected(self):
        with self.assertRaises(ValueError):
            unpack_ternary_codes(np.array([255], dtype=np.uint8), 4)

    def test_quantize_and_decode_shape(self):
        matrix = np.array([[-2.0, -1.0, 0.0, 1.0], [2.0, 0.5, -0.5, 0.0]], dtype=np.float32)
        packed, scales, padding = quantize_weight(matrix, group_size=64, threshold_factor=0.7)
        decoded = dequantize_weight(packed, scales, matrix.shape, group_size=64)
        self.assertEqual(padding, 56)
        self.assertEqual(decoded.shape, matrix.shape)
        self.assertTrue(np.isfinite(decoded).all())
        self.assertTrue(set(np.unique(decoded)).issubset(set(np.unique(np.concatenate([scales * -1, scales * 0, scales])))))

    def test_auto_calibration_is_no_worse_than_fixed_baseline(self):
        rng = np.random.default_rng(123)
        matrix = rng.normal(size=(32, 512)).astype(np.float32)
        _, _, _, automatic = quantize_weight(
            matrix, group_size=64, threshold_mode="auto", return_stats=True
        )
        _, _, _, fixed = quantize_weight(
            matrix, group_size=64, threshold_mode="fixed",
            threshold_factor=0.7, return_stats=True
        )
        self.assertLessEqual(automatic["mse"], fixed["mse"] + 1e-7)
        self.assertTrue(0.25 <= automatic["threshold_factor_min"] <= 1.5)
        self.assertTrue(0.25 <= automatic["threshold_factor_max"] <= 1.5)
        self.assertTrue(0.0 <= automatic["zero_fraction"] <= 1.0)
        self.assertTrue(-1.0 <= automatic["cosine_similarity"] <= 1.0)

    def test_auto_threshold_selects_a_data_adaptive_boundary(self):
        rng = np.random.default_rng(987)
        matrix = rng.normal(size=(1, 64)).astype(np.float32)
        _, _, _, stats = quantize_weight(
            matrix, group_size=64, threshold_mode="auto", return_stats=True
        )
        mean = np.abs(matrix).mean()
        selected_cutoff = stats["threshold_factor_mean"] * mean
        magnitudes = np.sort(np.abs(matrix.reshape(-1)))[::-1]
        midpoints = (magnitudes[:-1] + magnitudes[1:]) * 0.5
        self.assertTrue(np.any(np.isclose(selected_cutoff, midpoints, rtol=1e-6, atol=1e-7)))
        self.assertGreater(stats["active_fraction"], 0.0)
        self.assertLess(stats["active_fraction"], 1.0)

    def test_auto_threshold_handles_all_zero_groups(self):
        matrix = np.zeros((1, 64), dtype=np.float32)
        packed, scales, padding, stats = quantize_weight(
            matrix, group_size=64, threshold_mode="auto", return_stats=True
        )
        decoded = dequantize_weight(packed, scales, matrix.shape, group_size=64)
        np.testing.assert_array_equal(decoded, matrix)
        self.assertEqual(stats["active_fraction"], 0.0)
        self.assertEqual(padding, 0)

    def test_large_matrix_crosses_internal_group_batch_boundary(self):
        matrix = np.linspace(-2.0, 2.0, 64 * 8193, dtype=np.float32).reshape(1, -1)
        packed, scales, padding, stats = quantize_weight(
            matrix, group_size=64, threshold_mode="auto", return_stats=True
        )
        self.assertEqual(padding, 0)
        self.assertEqual(packed.size, matrix.size // 4)
        self.assertEqual(scales.size, matrix.size // 64)
        self.assertTrue(np.isfinite(stats["relative_rmse"]))

    def test_non_finite_and_empty_matrices_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            quantize_weight(np.array([[np.nan]], dtype=np.float32))
        with self.assertRaises(ValueError):
            quantize_weight(np.empty((0, 4), dtype=np.float32))

    def test_negative_packed_code_is_rejected(self):
        with self.assertRaises(ValueError):
            pack_ternary_codes(np.array([0, -1, 1, 2], dtype=np.int8))

    def test_dequantize_rejects_short_or_mismatched_buffers(self):
        with self.assertRaises(ValueError):
            unpack_ternary_codes(np.array([1], dtype=np.uint8), 5)
        with self.assertRaisesRegex(ValueError, "scale count"):
            dequantize_weight(np.zeros(16, dtype=np.uint8), np.array([], dtype=np.float16), (1, 4), 64)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            quantize_weight(np.ones((2, 2), dtype=np.float32), 64, 2.0)

    def test_protected_tensors(self):
        matrix = np.ones((4, 4), dtype=np.float16)
        self.assertTrue(should_quantize_weight("model.layers.0.self_attn.q_proj.weight", matrix))
        self.assertTrue(should_quantize_weight("model.layers.0.self_attn.o_proj.weight", matrix))
        # Legacy architectures name the attention output projection "output.dense";
        # it is a transformer block weight, not the final language-model head.
        self.assertTrue(should_quantize_weight("model.layers.0.attention.output.dense.weight", matrix))
        self.assertFalse(should_quantize_weight("model.embed_tokens.weight", matrix))
        self.assertFalse(should_quantize_weight("lm_head.weight", matrix))
        self.assertFalse(should_quantize_weight("model.output.weight", matrix))
        self.assertFalse(should_quantize_weight("model.decoder.output_layer.weight", matrix))
        self.assertFalse(should_quantize_weight("model.layers.0.input_layernorm.weight", matrix))
        self.assertFalse(should_quantize_weight("model.layers.0.self_attn.q_proj.bias", matrix))
        self.assertTrue(should_quantize_weight("model.embed_tokens.weight", matrix, preserve_embeddings=False))
        self.assertFalse(should_quantize_weight("model.vision_tower.layers.0.proj.weight", matrix))
        self.assertTrue(should_quantize_weight("model.vision_tower.layers.0.proj.weight", matrix, preserve_vision=False))

    def test_bfloat16_weights_are_eligible_for_ternary(self):
        try:
            import ml_dtypes
        except ImportError:
            self.skipTest("ml_dtypes is not installed in this test environment")
        matrix = np.ones((2, 64), dtype=ml_dtypes.bfloat16)
        self.assertTrue(should_quantize_weight("model.layers.0.self_attn.q_proj.weight", matrix))


class TernaryArtifactTests(unittest.TestCase):
    def test_verifier_rejects_missing_or_corrupt_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text(json.dumps({"forge_ternary": {"format": "forge-ternary-v2"}}))
            (root / "README.txt").write_text("Forge ternary test artifact")
            (root / "weights.forgebin").write_bytes(b"\x00\x01")
            manifest = {
                "format": "forge-ternary-v2",
                "data_file": "weights.forgebin",
                "artifact_bytes": 0,
                "quantized_matrices": 0,
                "quantized_parameters": 0,
                "tensor_map": {},
            }
            (root / "forge_ternary.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "no tensor map"):
                verify_ternary_artifact(root)

    def test_mocked_directory_export_and_verification(self):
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

        tensors = {
            "model.layers.0.self_attn.q_proj.weight": np.linspace(-1.5, 1.5, 128, dtype=np.float32).reshape(2, 64),
            "model.embed_tokens.weight": np.arange(16, dtype=np.float32).reshape(4, 4),
            "model.norm.weight": np.ones(4, dtype=np.float32),
        }
        safe_open_module = types.ModuleType("safetensors")
        safe_open_module.safe_open = lambda path, framework=None: FakeReader(tensors)
        mlx_module = types.ModuleType("mlx")
        mlx_module.__path__ = []
        mlx_core = types.ModuleType("mlx.core")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            destination = root / "ternary"
            source.mkdir()
            (source / "model.safetensors").write_bytes(b"synthetic safetensors fixture")
            (source / "config.json").write_text(json.dumps({"model_type": "test"}))
            (source / "tokenizer_config.json").write_text("{}")

            with patch.dict(sys.modules, {
                "safetensors": safe_open_module,
                "mlx": mlx_module,
                "mlx.core": mlx_core,
            }):
                report = quantize_model_directory(
                    source, destination, group_size=64, threshold_mode="auto"
                )

            verification = verify_ternary_artifact(destination)
            self.assertTrue(verification["valid"])
            self.assertEqual(report["artifact_bytes"], verification["artifact_bytes"])
            self.assertEqual(verification["quantized_matrices"], 1)
            self.assertEqual(verification["quantized_parameters"], 128)
            manifest = json.loads((destination / "forge_ternary.json").read_text())
            self.assertEqual(manifest["tensor_map"]["model.embed_tokens.weight"]["kind"], "preserved")
            self.assertEqual(manifest["tensor_map"]["model.layers.0.self_attn.q_proj.weight"]["kind"], "ternary")
            self.assertTrue((destination / "tokenizer_config.json").is_file())

    def test_bfloat16_directory_export_quantizes_weights(self):
        try:
            import ml_dtypes
        except ImportError:
            self.skipTest("ml_dtypes is not installed in this test environment")

        class FakeReader:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def keys(self):
                return ["model.layers.0.self_attn.q_proj.weight"]
            def get_tensor(self, key):
                return np.linspace(-1.0, 1.0, 128, dtype=np.float32).reshape(2, 64).astype(ml_dtypes.bfloat16)

        safe_open_module = types.ModuleType("safetensors")
        safe_open_module.safe_open = lambda path, framework=None: FakeReader()
        mlx_module = types.ModuleType("mlx")
        mlx_module.__path__ = []
        mlx_core = types.ModuleType("mlx.core")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, destination = root / "source", root / "ternary"
            source.mkdir()
            (source / "model.safetensors").write_bytes(b"synthetic BF16 safetensors fixture")
            (source / "config.json").write_text(json.dumps({"model_type": "test"}), encoding="utf-8")
            with patch.dict(sys.modules, {
                "safetensors": safe_open_module, "mlx": mlx_module, "mlx.core": mlx_core,
            }):
                report = quantize_model_directory(source, destination, group_size=64)
            self.assertEqual(report["quantized_matrices"], 1)
            self.assertEqual(report["quantized_parameters"], 128)
            self.assertTrue(verify_ternary_artifact(destination)["valid"])

    def test_verifier_detects_payload_corruption(self):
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

        tensors = {
            "model.layers.0.self_attn.q_proj.weight": np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(1, 64),
        }
        safe_open_module = types.ModuleType("safetensors")
        safe_open_module.safe_open = lambda path, framework=None: FakeReader(tensors)
        mlx_module = types.ModuleType("mlx")
        mlx_module.__path__ = []
        mlx_core = types.ModuleType("mlx.core")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            destination = root / "ternary"
            source.mkdir()
            (source / "model.safetensors").write_bytes(b"synthetic")
            (source / "config.json").write_text("{}")
            with patch.dict(sys.modules, {"safetensors": safe_open_module, "mlx": mlx_module, "mlx.core": mlx_core}):
                quantize_model_directory(source, destination, group_size=64)
            with (destination / "weights.forgebin").open("ab") as payload:
                payload.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "payload has an overlap or gap|byte count|not fully referenced"):
                verify_ternary_artifact(destination)


class _Reader:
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


def _fake_mlx(readers_by_file, mlx_core=None):
    safe_open_module = types.ModuleType("safetensors")
    safe_open_module.safe_open = lambda path, framework=None: readers_by_file[Path(path).name]
    mlx_module = types.ModuleType("mlx")
    mlx_module.__path__ = []
    return {
        "safetensors": safe_open_module,
        "mlx": mlx_module,
        "mlx.core": mlx_core or types.ModuleType("mlx.core"),
    }


class TernaryIntegrityTests(unittest.TestCase):
    KEY = "model.layers.0.self_attn.q_proj.weight"

    def _export(self, temp):
        root = Path(temp)
        source, destination = root / "source", root / "ternary"
        source.mkdir()
        (source / "model.safetensors").write_bytes(b"synthetic")
        (source / "config.json").write_text("{}", encoding="utf-8")
        # 130 values in 64-wide groups: 62 padding slots in the final group.
        matrix = np.linspace(-1.0, 1.0, 130, dtype=np.float32).reshape(2, 65)
        with patch.dict(sys.modules, _fake_mlx({"model.safetensors": _Reader({self.KEY: matrix})})):
            quantize_model_directory(source, destination, group_size=64)
        return destination

    def _entry(self, destination):
        manifest = json.loads((destination / "forge_ternary.json").read_text(encoding="utf-8"))
        return manifest["tensor_map"][self.KEY]

    def _poke(self, destination, offset, data):
        with (destination / "weights.forgebin").open("r+b") as handle:
            handle.seek(offset)
            handle.write(data)

    def test_verifier_accepts_clean_export(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertTrue(verify_ternary_artifact(self._export(temp))["valid"])

    def test_verifier_rejects_reserved_code_three(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = self._export(temp)
            self._poke(destination, self._entry(destination)["codes_storage"]["offset"], b"\xff")
            with self.assertRaisesRegex(ValueError, "reserved code 3"):
                verify_ternary_artifact(destination)

    def test_verifier_rejects_non_finite_scale(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = self._export(temp)
            self._poke(destination, self._entry(destination)["scales_storage"]["offset"],
                       np.float16(np.nan).tobytes())
            with self.assertRaisesRegex(ValueError, "non-finite"):
                verify_ternary_artifact(destination)

    def test_verifier_rejects_non_zero_padding(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = self._export(temp)
            # Byte 32 holds values 128..131; values 130 and 131 are padding.
            codes_offset = self._entry(destination)["codes_storage"]["offset"]
            self._poke(destination, codes_offset + 32, b"\x00")
            with self.assertRaisesRegex(ValueError, "padding"):
                verify_ternary_artifact(destination)

    def test_cross_shard_mlx_quantized_weight_is_ternarized(self):
        # MLX may place a packed weight and its scales/biases in different shards.
        dense = np.linspace(-1.0, 1.0, 512, dtype=np.float32).reshape(8, 64)
        mlx_core = types.ModuleType("mlx.core")
        mlx_core.array = lambda value: value
        mlx_core.float32 = np.float32
        mlx_core.dequantize = lambda w, s, b, group_size, bits, mode: dense.copy()
        down = "model.layers.0.mlp.down_proj"
        shard_a = _Reader({
            down + ".weight": np.arange(64, dtype=np.uint32).reshape(8, 8),
            "model.layers.0.mlp.up_proj.weight": np.linspace(-1, 1, 128, dtype=np.float32).reshape(2, 64),
        })
        shard_b = _Reader({
            down + ".scales": np.full((8, 1), 0.5, dtype=np.float16),
            down + ".biases": np.zeros((8, 1), dtype=np.float16),
        })
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, destination = root / "source", root / "ternary"
            source.mkdir()
            (source / "a.safetensors").write_bytes(b"shard a")
            (source / "b.safetensors").write_bytes(b"shard b")
            (source / "config.json").write_text(json.dumps(
                {"quantization": {"group_size": 64, "bits": 4}}), encoding="utf-8")
            with patch.dict(sys.modules, _fake_mlx({"a.safetensors": shard_a, "b.safetensors": shard_b}, mlx_core)):
                quantize_model_directory(source, destination, group_size=64)
            manifest = json.loads((destination / "forge_ternary.json").read_text(encoding="utf-8"))
            entry = manifest["tensor_map"][down + ".weight"]
            self.assertEqual(entry["kind"], "ternary")
            self.assertEqual(entry["source_quantization"]["bits"], 4)
            self.assertNotIn(down + ".scales", manifest["tensor_map"])
            self.assertTrue(verify_ternary_artifact(destination)["valid"])


if __name__ == "__main__":
    unittest.main()

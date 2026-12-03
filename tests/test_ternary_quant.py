"""Tests for Forge's packed ternary representation and layer selection."""
from __future__ import annotations

import unittest

import numpy as np

from ternary_quant import (
    dequantize_weight,
    pack_ternary_codes,
    quantize_weight,
    should_quantize_weight,
    unpack_ternary_codes,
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
            dequantize_weight(np.array([0], dtype=np.uint8), np.array([], dtype=np.float16), (1, 4), 64)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            quantize_weight(np.ones((2, 2), dtype=np.float32), 64, 2.0)

    def test_protected_tensors(self):
        matrix = np.ones((4, 4), dtype=np.float16)
        self.assertTrue(should_quantize_weight("model.layers.0.self_attn.q_proj.weight", matrix))
        self.assertFalse(should_quantize_weight("model.embed_tokens.weight", matrix))
        self.assertFalse(should_quantize_weight("lm_head.weight", matrix))
        self.assertFalse(should_quantize_weight("model.layers.0.input_layernorm.weight", matrix))
        self.assertFalse(should_quantize_weight("model.layers.0.self_attn.q_proj.bias", matrix))
        self.assertTrue(should_quantize_weight("model.embed_tokens.weight", matrix, preserve_embeddings=False))
        self.assertFalse(should_quantize_weight("model.vision_tower.layers.0.proj.weight", matrix))
        self.assertTrue(should_quantize_weight("model.vision_tower.layers.0.proj.weight", matrix, preserve_vision=False))


if __name__ == "__main__":
    unittest.main()

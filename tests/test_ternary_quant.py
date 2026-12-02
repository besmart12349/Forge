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

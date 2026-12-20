"""Tests for the local MoE conversion planner."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import moe_builder


class MoEBuilderTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_hidden_layers": 24,
            "torch_dtype": "bfloat16",
        }

    def test_split_config_uses_equal_expert_width_and_mixtral_keys(self):
        result = moe_builder.make_moe_config(self.config, 8, 2, "split")
        self.assertEqual(result["model_type"], "mixtral")
        self.assertEqual(result["architectures"], ["MixtralForCausalLM"])
        self.assertEqual(result["num_local_experts"], 8)
        self.assertEqual(result["num_experts_per_tok"], 2)
        self.assertEqual(result["intermediate_size"], 512)

    def test_replicate_config_keeps_full_expert_width(self):
        result = moe_builder.make_moe_config(self.config, 8, 2, "replicate")
        self.assertEqual(result["intermediate_size"], 4096)

    def test_split_is_smaller_than_full_expert_replication(self):
        inspection = {
            "hidden_size": 1024, "intermediate_size": 4096,
            "num_hidden_layers": 24, "torch_dtype": "bfloat16",
            "weight_bytes": 2_000_000_000,
        }
        split = moe_builder.estimate_moe_size(inspection, 8, 2, "split")
        replicated = moe_builder.estimate_moe_size(inspection, 8, 2, "replicate")
        self.assertLess(split["estimated_output_bytes"], replicated["estimated_output_bytes"])
        self.assertLess(split["estimated_total_parameters"], replicated["estimated_total_parameters"])

    def test_rejects_invalid_expert_topology(self):
        with self.assertRaises(moe_builder.MoEBuilderError):
            moe_builder.make_moe_config(self.config, 8, 8, "split")

    def test_qwen2_standard_dense_config_is_accepted(self):
        config = dict(
            self.config,
            model_type="qwen2",
            attention_bias=False,
            mlp_bias=False,
            use_sliding_window=False,
            num_attention_heads=16,
            head_dim=64,
            sliding_window=4096,
        )
        result = moe_builder.make_moe_config(config, 8, 2, "split")
        self.assertEqual(result["model_type"], "mixtral")
        self.assertEqual(result["architectures"], ["MixtralForCausalLM"])
        self.assertNotIn("sliding_window", result)

    def test_qwen2_attention_bias_is_rejected(self):
        config = dict(
            self.config,
            model_type="qwen2",
            attention_bias=True,
            mlp_bias=False,
            use_sliding_window=False,
        )
        with self.assertRaisesRegex(moe_builder.MoEBuilderError, "biases"):
            moe_builder.make_moe_config(config, 8, 2, "split")

    def test_rejects_unregistered_architecture_with_scoped_error(self):
        config = dict(self.config, model_type="phi3")
        with self.assertRaisesRegex(moe_builder.MoEBuilderError, "no conversion adapter"):
            moe_builder.make_moe_config(config, 8, 2, "split")

    def test_supported_model_types_with_vision_config_are_rejected(self):
        config = dict(
            self.config,
            vision_config={"hidden_size": 1536},
            image_token_id=200092,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (root / "model.safetensors").write_bytes(b"placeholder")
            result = moe_builder.inspect_dense_model(root)
        self.assertFalse(result["supported"])
        self.assertTrue(result["is_multimodal"])
        self.assertIn("vision encoder", result["reason"])

    def test_muse_glimmer_gets_architecture_specific_explanation(self):
        config = {
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "dtype": "float16",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 52,
            },
            "vision_config": {"hidden_size": 1536},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (root / "model.safetensors").write_bytes(b"placeholder")
            result = moe_builder.inspect_dense_model(root)
        self.assertFalse(result["supported"])
        self.assertEqual(result["hidden_size"], 6656)
        self.assertEqual(result["num_hidden_layers"], 52)
        self.assertTrue(result["is_multimodal"])
        self.assertIn("hybrid-attention text decoder", result["reason"])
        self.assertIn("not a Forge-wide model ban", result["reason"])


if __name__ == "__main__":
    unittest.main()

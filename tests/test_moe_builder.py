"""Tests for the local MoE conversion planner."""
from __future__ import annotations

import unittest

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

    def test_rejects_unsupported_architecture(self):
        config = dict(self.config, model_type="qwen2")
        with self.assertRaises(moe_builder.MoEBuilderError):
            moe_builder.make_moe_config(config, 8, 2, "split")


if __name__ == "__main__":
    unittest.main()

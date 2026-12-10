"""Offline architecture-routing tests for Forge's Ternary export."""
import json
import tempfile
import unittest
from pathlib import Path

from ternary_export import _is_mlx_vlm_checkpoint, parse_args


class TernaryExportRoutingTests(unittest.TestCase):
    def test_ministral3_uses_vlm_export_path(self):
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "model"
            model.mkdir()
            (model / "config.json").write_text(json.dumps({
                "model_type": "mistral3",
                "architectures": ["Mistral3ForConditionalGeneration"],
            }), encoding="utf-8")
            self.assertTrue(_is_mlx_vlm_checkpoint(model))

    def test_dense_text_model_keeps_mlx_lm_export_path(self):
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "model"
            model.mkdir()
            (model / "config.json").write_text(json.dumps({
                "model_type": "qwen2",
                "architectures": ["Qwen2ForCausalLM"],
            }), encoding="utf-8")
            self.assertFalse(_is_mlx_vlm_checkpoint(model))

    def test_parser_accepts_optional_mlx_output_for_dual_export(self):
        args = parse_args([
            "--model", "/tmp/model",
            "--adapter-path", "/tmp/adapter",
            "--save-path", "/tmp/bundle/Ternary",
            "--mlx-output-path", "/tmp/bundle/MLX",
        ])
        self.assertEqual(args.mlx_output_path, "/tmp/bundle/MLX")


if __name__ == "__main__":
    unittest.main()

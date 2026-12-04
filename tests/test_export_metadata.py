"""Tests for Forge model identity metadata and provenance handling."""
import json
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import model_metadata


class ExportMetadataTests(unittest.TestCase):
    def test_model_identity_is_applied_without_rewriting_architecture(self):
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp) / "model"
            model_dir.mkdir()
            config = {
                "_name_or_path": "/private/cache/models--org--base/snapshots/abc",
                "model_type": "qwen2",
                "architectures": ["Qwen2ForCausalLM"],
                "hidden_size": 2048,
                "num_hidden_layers": 24,
            }
            (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (model_dir / "weights.safetensors").write_bytes(b"weights")
            result = model_metadata.apply_export_metadata(
                model_dir,
                {
                    "name": "I/O-2 Hydrogen",
                    "description": "A compact assistant model.",
                    "author": "Foundation",
                    "version": "1.0",
                    "license": "apache-2.0",
                    "pipeline_tag": "text-generation",
                    "tags": "foundation, mlx, assistant",
                    "languages": "en",
                    "system_prompt": "You are I/O-2 Hydrogen.",
                },
                source_model="org/base-model",
                repo_id="foundation/io-2-hydrogen",
                output_format="mlx",
            )
            updated = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(updated["_name_or_path"], "foundation/io-2-hydrogen")
            self.assertEqual(updated["model_type"], "qwen2")
            self.assertEqual(updated["architectures"], ["Qwen2ForCausalLM"])
            self.assertEqual(updated["hidden_size"], 2048)
            self.assertEqual(result["base_model"], "org/base-model")
            manifest = json.loads((model_dir / "forge_model_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["identity"]["name"], "I/O-2 Hydrogen")
            self.assertEqual(manifest["system_prompt"]["value"], "You are I/O-2 Hydrogen.")
            card = (model_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn('base_model: "org/base-model"', card)
            self.assertIn("I/O-2 Hydrogen", card)
            self.assertIn("architecture and tokenizer compatibility", card.lower())
            self.assertNotIn("/private/cache", card)
            self.assertTrue((model_dir / "weights.safetensors").exists())

    def test_gguf_metadata_is_written_as_sidecars(self):
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "model.gguf"
            model.write_bytes(b"GGUF")
            model_metadata.apply_export_metadata(
                model, {"name": "Brand Model", "system_prompt": "Be helpful."},
                source_model="/Users/example/model", output_format="gguf",
            )
            manifest = json.loads(Path(str(model) + ".metadata.json").read_text(encoding="utf-8"))
            self.assertIsNone(manifest["provenance"]["source_model"])
            self.assertIn("local path omitted", manifest["provenance"]["source_label"])
            self.assertTrue(Path(str(model) + ".README.md").exists())

    def test_website_requires_http_scheme(self):
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp) / "model"
            model_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "Project URL"):
                model_metadata.apply_export_metadata(model_dir, {
                    "name": "Model", "website": "javascript:alert(1)"
                })


if __name__ == "__main__":
    unittest.main()

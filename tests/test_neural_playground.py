"""Structural inspection and checkpoint-surgery tests for Neural Playground."""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import neural_playground as neural


def _write_model(root: Path, layers: int = 4, repeated: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "hidden_size": 4, "intermediate_size": 8,
        "num_hidden_layers": layers, "num_attention_heads": 2,
        "num_key_value_heads": 2, "vocab_size": 32,
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "tokenizer_config.json").write_text('{"tokenizer_class":"LlamaTokenizer"}', encoding="utf-8")

    tensors = {}
    tensors["model.embed_tokens.weight"] = ([32, 4], [0.1] * 128)
    for index in range(layers):
        for suffix, shape in (
            ("self_attn.q_proj.weight", [4, 4]),
            ("self_attn.k_proj.weight", [4, 4]),
            ("self_attn.v_proj.weight", [4, 4]),
            ("self_attn.o_proj.weight", [4, 4]),
            ("mlp.up_proj.weight", [8, 4]),
            ("mlp.down_proj.weight", [4, 8]),
            ("input_layernorm.weight", [4]),
        ):
            element_count = 1
            for dimension in shape:
                element_count *= dimension
            values = [float(index + 1)] * element_count
            if repeated:
                values = [1.0] * len(values)
            tensors["model.layers." + str(index) + "." + suffix] = (shape, values)
    tensors["model.norm.weight"] = ([4], [1.0] * 4)
    tensors["lm_head.weight"] = ([32, 4], [0.25] * 128)

    header = {"__metadata__": {"format": "pt"}}
    payloads = []
    offset = 0
    for name, (shape, values) in tensors.items():
        payload = struct.pack("<" + "f" * len(values), *values)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(payload)]}
        offset += len(payload)
        payloads.append(payload)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    with (root / "model.safetensors").open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for payload in payloads:
            handle.write(payload)
    return root


def _tensor_bytes(model_path: Path, key: str) -> bytes:
    info = neural.read_safetensors_header(model_path / "model.safetensors")
    spec = info["header"][key]
    start, end = spec["data_offsets"]
    with (model_path / "model.safetensors").open("rb") as handle:
        handle.seek(info["data_start"] + start)
        return handle.read(end - start)


class NeuralPlaygroundTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = _write_model(self.root / "source")

    def tearDown(self):
        self.temp.cleanup()

    def test_analyzer_reads_real_tensor_shapes_and_assigns_roles(self):
        result = neural.analyze_model_directory(self.source, "Test Llama")
        self.assertEqual(result["layer_count"], 4)
        self.assertEqual(result["architecture"]["hidden_size"], 4)
        self.assertEqual(len(result["layers"]), 4)
        self.assertGreater(result["total_parameters"], 0)
        components = result["layers"][0]["components"]
        self.assertIn("attention", {item["id"] for item in components})
        self.assertIn("feed_forward", {item["id"] for item in components})
        self.assertEqual(result["analysis_method"].startswith("Safetensors"), True)

    def test_optimizer_uses_sampled_neighbor_weight_similarity(self):
        result = neural.optimize_architecture(self.source)
        self.assertGreaterEqual(len(result["adjacent_comparisons"]), 1)
        self.assertTrue(result["candidate_removals"])
        self.assertTrue(all(0 < index < 3 for index in result["candidate_removals"]))
        self.assertIn("heuristic", result["limitation"])

    def test_pruning_reindexes_weights_and_updates_model_config(self):
        output = self.root / "optimized"
        original = _tensor_bytes(self.source, "model.layers.2.self_attn.q_proj.weight")
        result = neural.prune_model_directory(self.source, output, [0, 2, 3], "Compact model")
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["num_hidden_layers"], 3)
        self.assertEqual(result["removed_layers"], [1])
        self.assertTrue((output / "tokenizer_config.json").is_file())
        self.assertFalse((output / "model.safetensors").is_symlink())
        info = neural.read_safetensors_header(output / "model.safetensors")
        keys = set(info["header"])
        self.assertIn("model.layers.0.self_attn.q_proj.weight", keys)
        self.assertIn("model.layers.1.self_attn.q_proj.weight", keys)
        self.assertIn("model.layers.2.self_attn.q_proj.weight", keys)
        self.assertNotIn("model.layers.3.self_attn.q_proj.weight", keys)
        self.assertEqual(_tensor_bytes(output, "model.layers.1.self_attn.q_proj.weight"), original)
        index = json.loads((output / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.assertEqual(index["weight_map"]["model.layers.1.self_attn.q_proj.weight"], "model.safetensors")
        self.assertTrue((output / "forge_neural_architecture.json").is_file())
        # The source remains a four-layer model and its original layer-2 key is untouched.
        self.assertEqual(json.loads((self.source / "config.json").read_text())["num_hidden_layers"], 4)
        self.assertIn("model.layers.2.self_attn.q_proj.weight", neural.read_safetensors_header(self.source / "model.safetensors")["header"])

    def test_pruning_rejects_all_layers_and_invalid_indices(self):
        with self.assertRaises(ValueError):
            neural.prune_model_directory(self.source, self.root / "all-kept", [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            neural.prune_model_directory(self.source, self.root / "bad-index", [0, 1, 8])

    def test_pruning_rejects_overlapping_paths_and_existing_destination(self):
        with self.assertRaises(ValueError):
            neural.prune_model_directory(self.source, self.source / "inside", [0, 2, 3])
        exists = self.root / "existing"
        exists.mkdir()
        with self.assertRaises(FileExistsError):
            neural.prune_model_directory(self.source, exists, [0, 2, 3])

    def test_multimodal_config_is_not_surgically_edited(self):
        (self.source / "config.json").write_text(json.dumps({
            "model_type": "llava", "num_hidden_layers": 4, "vision_config": {"hidden_size": 16}
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Multimodal surgery"):
            neural.analyze_model_directory(self.source)


if __name__ == "__main__":
    unittest.main()

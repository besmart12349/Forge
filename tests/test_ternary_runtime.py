"""Offline tests for Forge Ternary benchmark materialization."""
import json
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from ternary_quant import FORMAT_NAME, pack_ternary_codes
from ternary_runtime import materialize_ternary_model


class TernaryRuntimeTests(unittest.TestCase):
    def test_reconstructs_verified_artifact_as_safetensors_without_mutating_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "ternary"
            output = Path(temp) / "prepared"
            root.mkdir()
            payload = bytearray()
            tensor_map = {}

            def append(array):
                value = np.ascontiguousarray(array)
                offset = len(payload)
                payload.extend(value.tobytes())
                return {"offset": offset, "nbytes": value.nbytes,
                        "dtype": value.dtype.str, "shape": list(value.shape)}

            preserved = np.asarray([1.25, -2.5], dtype=np.float32)
            tensor_map["model.embed_tokens.weight"] = {
                "kind": "preserved", "storage": append(preserved),
                "shape": [2], "stored_shape": [2], "dtype": "float32",
                "source_quantization": None,
            }
            codes = pack_ternary_codes(np.full(128, 2, dtype=np.uint8))
            scales = np.asarray([2.0, 3.0], dtype=np.float16)
            codes_storage = append(codes)
            scales_storage = append(scales)
            tensor_map["model.layers.0.self_attn.q_proj.weight"] = {
                "kind": "ternary", "codes_storage": codes_storage,
                "scales_storage": scales_storage, "shape": [2, 64],
                "source_dtype": "float32", "group_size": 64, "padding": 0,
                "source_quantization": None,
            }
            (root / "weights.forgebin").write_bytes(payload)
            (root / "config.json").write_text(json.dumps({
                "model_type": "test",
                "forge_ternary": {"format": FORMAT_NAME, "data_file": "weights.forgebin"},
            }), encoding="utf-8")
            (root / "README.txt").write_text("Forge Ternary test artifact", encoding="utf-8")
            (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            manifest = {
                "format": FORMAT_NAME, "data_file": "weights.forgebin",
                "source_quantization": None, "tensor_map": tensor_map,
                "quantized_matrices": 1, "quantized_parameters": 128,
                "artifact_bytes": 0,
            }
            manifest_path = root / "forge_ternary.json"
            for _ in range(4):
                manifest_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
                manifest["artifact_bytes"] = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())

            result = materialize_ternary_model(root, output)
            self.assertEqual(result["tensor_count"], 2)
            self.assertTrue((root / "weights.forgebin").is_file())
            self.assertFalse((output / "forge_ternary.json").exists())
            self.assertTrue((output / "tokenizer_config.json").is_file())
            self.assertNotIn("forge_ternary", json.loads((output / "config.json").read_text()))

            model_file = (output / "model.safetensors").read_bytes()
            header_size = struct.unpack("<Q", model_file[:8])[0]
            header = json.loads(model_file[8:8 + header_size].decode("utf-8"))
            data = memoryview(model_file)[8 + header_size:]
            preserved_info = header["model.embed_tokens.weight"]
            p0, p1 = preserved_info["data_offsets"]
            restored_preserved = np.frombuffer(data[p0:p1], dtype=np.float32)
            np.testing.assert_array_equal(restored_preserved, preserved)

            ternary_info = header["model.layers.0.self_attn.q_proj.weight"]
            t0, t1 = ternary_info["data_offsets"]
            restored_ternary = np.frombuffer(data[t0:t1], dtype=np.float32).reshape(2, 64)
            np.testing.assert_array_equal(restored_ternary[0], np.full(64, 2.0, dtype=np.float32))
            np.testing.assert_array_equal(restored_ternary[1], np.full(64, 3.0, dtype=np.float32))

    def test_rejects_preserved_source_quantization_instead_of_guessing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "ternary"
            root.mkdir()
            (root / "config.json").write_text(json.dumps({
                "forge_ternary": {"format": FORMAT_NAME}
            }), encoding="utf-8")
            (root / "forge_ternary.json").write_text(json.dumps({
                "format": FORMAT_NAME, "source_quantization": {"bits": 4}
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not exist|manifest"):
                materialize_ternary_model(root, Path(temp) / "prepared")

    def test_reconstructs_preserved_quantized_layers_as_dense_mlx(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "ternary"
            output = Path(temp) / "prepared"
            root.mkdir()
            payload = bytearray()
            tensor_map = {}

            def append(array):
                value = np.ascontiguousarray(array)
                offset = len(payload)
                payload.extend(value.tobytes())
                return {"offset": offset, "nbytes": value.nbytes,
                        "dtype": value.dtype.str, "shape": list(value.shape)}

            tensor_map["model.embed_tokens.weight"] = {
                "kind": "preserved",
                "storage": append(np.asarray([[7]], dtype=np.uint32)),
                "shape": [1, 4], "stored_shape": [1, 1], "dtype": "uint32",
                "source_quantization": {"bits": 8, "group_size": 64, "mode": "affine"},
            }
            tensor_map["model.embed_tokens.scales"] = {
                "kind": "preserved", "storage": append(np.asarray([[1.0]], dtype=np.float16)),
                "shape": [1, 1], "stored_shape": [1, 1], "dtype": "float16",
                "source_quantization": None,
            }
            tensor_map["model.embed_tokens.biases"] = {
                "kind": "preserved", "storage": append(np.asarray([[0.0]], dtype=np.float16)),
                "shape": [1, 1], "stored_shape": [1, 1], "dtype": "float16",
                "source_quantization": None,
            }
            codes = pack_ternary_codes(np.full(64, 2, dtype=np.uint8))
            codes_storage = append(codes)
            scales_storage = append(np.asarray([2.0], dtype=np.float16))
            tensor_map["model.layers.0.self_attn.q_proj.weight"] = {
                "kind": "ternary", "codes_storage": codes_storage,
                "scales_storage": scales_storage, "shape": [1, 64],
                "source_dtype": "float32", "group_size": 64, "padding": 0,
                "source_quantization": {"bits": 8, "group_size": 64, "mode": "affine"},
            }

            (root / "weights.forgebin").write_bytes(payload)
            (root / "config.json").write_text(json.dumps({
                "model_type": "test",
                "forge_ternary": {"format": FORMAT_NAME, "data_file": "weights.forgebin"},
            }), encoding="utf-8")
            (root / "README.txt").write_text("Forge Ternary test artifact", encoding="utf-8")
            manifest = {
                "format": FORMAT_NAME, "data_file": "weights.forgebin",
                "source_quantization": {"bits": 8, "group_size": 64, "mode": "affine"},
                "tensor_map": tensor_map, "quantized_matrices": 1,
                "quantized_parameters": 64, "artifact_bytes": 0,
            }
            manifest_path = root / "forge_ternary.json"
            for _ in range(4):
                manifest_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
                manifest["artifact_bytes"] = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())

            mlx_module = types.ModuleType("mlx")
            mlx_module.__path__ = []
            mlx_core = types.ModuleType("mlx.core")
            mlx_core.array = lambda value: np.asarray(value)
            mlx_core.float16 = np.float16
            mlx_core.dequantize = lambda weight, scales, biases, **kwargs: np.asarray(
                [[1.25, -0.5, 0.25, -1.0]], dtype=np.float32
            )
            with patch.dict(sys.modules, {"mlx": mlx_module, "mlx.core": mlx_core}):
                result = materialize_ternary_model(root, output)

            self.assertEqual(result["tensor_count"], 2)
            self.assertNotIn("forge_ternary", json.loads((output / "config.json").read_text()))
            model_file = (output / "model.safetensors").read_bytes()
            header_size = struct.unpack("<Q", model_file[:8])[0]
            header = json.loads(model_file[8:8 + header_size].decode("utf-8"))
            self.assertNotIn("model.embed_tokens.scales", header)
            self.assertNotIn("model.embed_tokens.biases", header)
            weight_info = header["model.embed_tokens.weight"]
            self.assertEqual(weight_info["dtype"], "F16")
            self.assertEqual(weight_info["shape"], [1, 4])
            data = memoryview(model_file)[8 + header_size:]
            p0, p1 = weight_info["data_offsets"]
            restored = np.frombuffer(data[p0:p1], dtype=np.float16).reshape(1, 4)
            np.testing.assert_array_equal(restored, np.asarray([[1.25, -0.5, 0.25, -1.0]], dtype=np.float16))


if __name__ == "__main__":
    unittest.main()

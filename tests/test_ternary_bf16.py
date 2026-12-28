"""Regression: Forge Ternary export and reconstruction must accept BF16 tensors.

BF16 arrays (ml_dtypes) do not support the buffer protocol, so writing them with memoryview
failed for any checkpoint that stores norms or other preserved tensors in BF16. These tests use a
stub MLX module, so they run without Apple's MLX installed.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import ml_dtypes
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import save_file
    HAVE_DEPS = True
except ImportError:  # pragma: no cover - depends on the CI image
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "needs numpy, ml_dtypes and safetensors")
class Bf16TernaryRoundTripTests(unittest.TestCase):
    def test_bf16_preserved_and_eligible_tensors_export_and_reconstruct(self):
        import ternary_quant
        import ternary_runtime

        fake_mlx = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_mlx.core}), \
             tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            (source / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            rng = np.random.default_rng(3)
            weight = rng.standard_normal((64, 128)).astype(ml_dtypes.bfloat16)
            norm = np.ones(128, dtype=ml_dtypes.bfloat16)
            save_file({"layers.0.q_proj.weight": weight, "layers.0.input_layernorm.weight": norm},
                      str(source / "model.safetensors"))

            artifact = root / "artifact"
            ternary_quant.quantize_model_directory(source, artifact, group_size=64, log=lambda *a: None)
            self.assertTrue(ternary_quant.verify_ternary_artifact(artifact)["valid"])

            rebuilt = root / "rebuilt"
            ternary_runtime.materialize_ternary_model(artifact, rebuilt)

            with safe_open(str(rebuilt / "model.safetensors"), framework="np") as handle:
                rebuilt_norm = handle.get_tensor("layers.0.input_layernorm.weight")
                rebuilt_weight = handle.get_tensor("layers.0.q_proj.weight").astype(np.float32)
            self.assertEqual(rebuilt_norm.dtype, ml_dtypes.bfloat16)
            self.assertTrue(np.array_equal(rebuilt_norm.astype(np.float32), np.ones(128, np.float32)))
            original = weight.astype(np.float32)
            relative_rmse = np.sqrt(((rebuilt_weight - original) ** 2).mean()) / np.sqrt((original ** 2).mean())
            self.assertLess(float(relative_rmse), 1.0)


if __name__ == "__main__":
    unittest.main()

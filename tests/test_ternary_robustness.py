"""Regression: Forge Ternary exports must succeed for any weight magnitude and survive metadata finalization.

Uses a stub MLX module so the tests run without Apple's MLX installed.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import save_file
    HAVE_DEPS = True
except ImportError:  # pragma: no cover - depends on the CI image
    HAVE_DEPS = False


def _export(source_tensors, root, **kwargs):
    import ternary_quant

    source = root / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    save_file(source_tensors, str(source / "model.safetensors"))
    artifact = root / "artifact"
    ternary_quant.quantize_model_directory(source, artifact, group_size=64, log=lambda *a: None, **kwargs)
    return artifact


@unittest.skipUnless(HAVE_DEPS, "needs numpy and safetensors")
class TernaryRobustnessTests(unittest.TestCase):
    def setUp(self):
        self.fake_mlx = mock.MagicMock()
        self.patch = mock.patch.dict(sys.modules, {"mlx": self.fake_mlx, "mlx.core": self.fake_mlx.core})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_tiny_and_huge_magnitudes_export_and_reconstruct(self):
        import ternary_quant
        import ternary_runtime

        rng = np.random.default_rng(7)
        base = rng.standard_normal((32, 128)).astype(np.float32)
        for scale in (1e-9, 1e-7, 1e5, 1e8):
            with self.subTest(scale=scale), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                weight = (base * np.float32(scale)).astype(np.float32)
                artifact = _export({"layers.0.q_proj.weight": weight}, root)
                self.assertTrue(ternary_quant.verify_ternary_artifact(artifact)["valid"])

                rebuilt = root / "rebuilt"
                ternary_runtime.materialize_ternary_model(artifact, rebuilt)
                with safe_open(str(rebuilt / "model.safetensors"), framework="np") as handle:
                    decoded = handle.get_tensor("layers.0.q_proj.weight").astype(np.float64)
                relative_rmse = np.sqrt(((decoded - weight) ** 2).mean()) / np.sqrt((weight.astype(np.float64) ** 2).mean())
                self.assertLess(float(relative_rmse), 1.0)

    def test_metadata_finalization_keeps_forge_ternary_artifact_valid(self):
        import ternary_quant
        from model_metadata import apply_export_metadata

        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            artifact = _export({"layers.0.q_proj.weight": rng.standard_normal((16, 64)).astype(np.float32)}, root)
            self.assertTrue(ternary_quant.verify_ternary_artifact(artifact)["valid"])
            apply_export_metadata(
                artifact, {"name": "demo"}, source_model="demo/model",
                output_format="ternary", source_type="adapter",
            )
            self.assertTrue(ternary_quant.verify_ternary_artifact(artifact)["valid"])

    def test_scale_exponent_rejects_invalid_values(self):
        import ternary_quant

        packed = np.zeros(16, dtype=np.uint8)
        scales = np.ones(1, dtype=np.float16)
        with self.assertRaises(ValueError):
            ternary_quant.dequantize_weight(packed, scales, (1, 4), 64, scale_exponent=500)
        with self.assertRaises(ValueError):
            ternary_quant.dequantize_weight(packed, scales, (1, 4), 64, scale_exponent=True)


if __name__ == "__main__":
    unittest.main()

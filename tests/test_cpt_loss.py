"""Numerical checks: Forge's chunked CPT loss must equal mlx-lm's default loss.

Skipped when MLX is not installed (for example on Linux CI); run on a Mac or with mlx[cpu].
"""
import importlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import mlx.core as mx
    from mlx_lm.tuner.trainer import default_loss
    import cpt_loss
    HAVE_MLX = True
except Exception:  # pragma: no cover - depends on the environment
    HAVE_MLX = False

BASE = dict(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            intermediate_size=64, rms_norm_eps=1e-5, head_dim=8, max_position_embeddings=128,
            attention_bias=False, mlp_bias=False, rope_theta=10000.0)
CASES = {
    "llama-tied": dict(model_type="llama", tie_word_embeddings=True),
    "llama-untied": dict(model_type="llama", tie_word_embeddings=False),
    "qwen2-untied": dict(model_type="qwen2", tie_word_embeddings=False),
    "gemma2": dict(model_type="gemma2", query_pre_attn_scalar=8, attn_logit_softcapping=50.0,
                   final_logit_softcapping=30.0, sliding_window=16),
    "cohere": dict(model_type="cohere", logit_scale=0.0625, layer_norm_eps=1e-5),
    "granite-tied": dict(model_type="granite", logits_scaling=8.0, attention_multiplier=0.25,
                         embedding_multiplier=1.0, residual_multiplier=1.0, tie_word_embeddings=True),
    "granite-untied": dict(model_type="granite", logits_scaling=8.0, attention_multiplier=0.25,
                           embedding_multiplier=1.0, residual_multiplier=1.0, tie_word_embeddings=False),
}


@unittest.skipUnless(HAVE_MLX, "needs MLX and mlx-lm")
class ChunkedCptLossTests(unittest.TestCase):
    def _model(self, extra):
        config = {**BASE, **extra}
        module = importlib.import_module("mlx_lm.models." + config["model_type"])
        return module.Model(module.ModelArgs.from_dict(config))

    def test_loss_matches_mlx_lm_for_every_supported_family(self):
        mx.random.seed(0)
        for name, extra in CASES.items():
            with self.subTest(name=name):
                model = self._model(extra)
                batch = mx.random.randint(0, 64, (2, 12))
                lengths = mx.array([[1, 12], [1, 12]])
                reference, _ = default_loss(model, batch, lengths)
                chunked, _ = cpt_loss.chunked_cpt_loss(model, batch, lengths, chunk_tokens=8)
                self.assertAlmostEqual(float(reference), float(chunked), places=4)

    def test_unlisted_family_is_refused(self):
        if not HAVE_MLX:
            self.skipTest("needs MLX")
        model = self._model(dict(model_type="llama", tie_word_embeddings=True))
        model.args.model_type = "gemma3n"
        model.model_type = "gemma3n"
        self.assertIsNone(cpt_loss.head_and_backbone(model))


if __name__ == "__main__":
    unittest.main()

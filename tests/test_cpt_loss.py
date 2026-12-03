"""Chunked CPT loss must match mlx-lm's default loss. Skipped where MLX is not installed (CI runs on Linux)."""
import importlib.util
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HAS_MLX = all(importlib.util.find_spec(name) is not None for name in ("mlx", "mlx_lm"))


@unittest.skipUnless(HAS_MLX, "MLX and mlx-lm are needed for the CPT loss check")
class ChunkedCptLossTests(unittest.TestCase):
    def make_model(self, tied: bool, vocab: int = 500):
        import mlx.core as mx
        from mlx_lm.models import llama

        args = llama.ModelArgs(model_type="llama", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                               num_attention_heads=4, rms_norm_eps=1e-5, vocab_size=vocab,
                               num_key_value_heads=4, tie_word_embeddings=tied)
        model = llama.Model(args)
        mx.eval(model.parameters())
        return model

    def compare(self, model):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from mlx_lm.tuner.trainer import default_loss
        from cpt_loss import chunked_cpt_loss

        mx.random.seed(0)
        batch = mx.random.randint(0, 500, (2, 37))
        lengths = mx.array([[1, 36], [1, 30]])
        (v1, n1), g1 = nn.value_and_grad(model, lambda m, b, l: default_loss(m, b, l))(model, batch, lengths)
        (v2, n2), g2 = nn.value_and_grad(model, lambda m, b, l: chunked_cpt_loss(m, b, l, chunk_tokens=16))(model, batch, lengths)
        mx.eval(v1, v2, g1, g2)
        self.assertEqual(int(n1), int(n2))
        self.assertAlmostEqual(float(v1), float(v2), places=5)
        grads1, grads2 = dict(tree_flatten(g1)), dict(tree_flatten(g2))
        self.assertEqual(set(grads1), set(grads2))
        for key in grads1:
            self.assertLess(float(mx.abs(grads1[key] - grads2[key]).max()), 1e-5, key)

    def test_untied_head_matches_default_loss(self):
        self.compare(self.make_model(tied=False))

    def test_tied_embeddings_match_default_loss(self):
        self.compare(self.make_model(tied=True))

    def test_biased_head_is_rejected_by_chunked_loss(self):
        import mlx.core as mx
        import mlx.nn as nn
        from cpt_loss import chunked_cpt_loss, head_and_backbone

        model = self.make_model(tied=False)
        model.lm_head = nn.Linear(32, 500, bias=True)
        self.assertIsNone(head_and_backbone(model))
        batch = mx.random.randint(0, 500, (2, 37))
        lengths = mx.array([[1, 36], [1, 30]])
        with self.assertRaisesRegex(RuntimeError, "LM-head layout"):
            chunked_cpt_loss(model, batch, lengths)

    def test_all_masked_batch_is_rejected_instead_of_returning_nan(self):
        import mlx.core as mx
        from cpt_loss import chunked_cpt_loss

        model = self.make_model(tied=False)
        batch = mx.random.randint(0, 500, (2, 37))
        lengths = mx.zeros((2, 2), dtype=mx.int32)
        with self.assertRaisesRegex(ValueError, "no target tokens"):
            chunked_cpt_loss(model, batch, lengths)

    def test_chunk_size_comes_from_environment(self):
        from cpt_loss import DEFAULT_CHUNK_TOKENS, chunk_tokens_from_env

        old = os.environ.pop("FORGE_CPT_LOSS_CHUNK", None)
        try:
            self.assertEqual(chunk_tokens_from_env(), DEFAULT_CHUNK_TOKENS)
            os.environ["FORGE_CPT_LOSS_CHUNK"] = "64"
            self.assertEqual(chunk_tokens_from_env(), 64)
            os.environ["FORGE_CPT_LOSS_CHUNK"] = "not-a-number"
            self.assertEqual(chunk_tokens_from_env(), DEFAULT_CHUNK_TOKENS)
        finally:
            os.environ.pop("FORGE_CPT_LOSS_CHUNK", None)
            if old is not None:
                os.environ["FORGE_CPT_LOSS_CHUNK"] = old


if __name__ == "__main__":
    unittest.main()

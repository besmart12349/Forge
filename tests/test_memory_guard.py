"""Tests for Forge's local MLX RAM governor; no MLX installation required."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memory_guard import (
    GIB,
    apply_local_training_profile,
    cache_limit_for_available_memory,
    calculate_mlx_memory_limit,
    cpt_chunk_for_available_memory,
    pressure_level,
)


class MemoryBudgetTests(unittest.TestCase):
    def test_24_gib_device_leaves_four_gib_plus_guard(self):
        total = 24 * GIB
        available = 23 * GIB
        rss = 1 * GIB
        active = int(0.8 * GIB)
        cache = int(0.1 * GIB)
        limit = calculate_mlx_memory_limit(total, available, rss, active, cache)
        self.assertLessEqual(limit, 20 * GIB)
        self.assertGreater(limit, 18 * GIB)

    def test_external_memory_pressure_reduces_mlx_budget(self):
        total = 24 * GIB
        comfortable = calculate_mlx_memory_limit(total, 20 * GIB, 2 * GIB, int(1.5 * GIB), int(0.25 * GIB))
        pressured = calculate_mlx_memory_limit(total, 7 * GIB, 8 * GIB, 6 * GIB, 1 * GIB)
        self.assertLess(pressured, comfortable)

    def test_does_not_set_limit_below_already_active_allocations(self):
        active = 9 * GIB
        limit = calculate_mlx_memory_limit(24 * GIB, 2 * GIB, 10 * GIB, active, 0)
        self.assertEqual(limit, active)

    def test_cache_is_reduced_as_free_headroom_falls(self):
        self.assertGreater(cache_limit_for_available_memory(16 * GIB), cache_limit_for_available_memory(6 * GIB))
        self.assertEqual(cache_limit_for_available_memory(4 * GIB), 0)

    def test_cpt_chunk_shrinks_under_memory_pressure(self):
        self.assertEqual(cpt_chunk_for_available_memory(12 * GIB), 32)
        self.assertEqual(cpt_chunk_for_available_memory(7 * GIB), 16)
        self.assertEqual(cpt_chunk_for_available_memory(5 * GIB), 8)

    def test_pressure_levels(self):
        self.assertEqual(pressure_level(12 * GIB), "normal")
        self.assertEqual(pressure_level(7 * GIB), "elevated")
        self.assertEqual(pressure_level(5 * GIB), "high")
        self.assertEqual(pressure_level(int(4.25 * GIB)), "critical")


class LocalTrainingProfileTests(unittest.TestCase):
    def test_24_gib_mlx_lm_gets_batch_one_checkpointing_and_1024_context(self):
        argv = ["-m", "mlx_lm", "lora", "--batch-size", "4", "--max-seq-length", "4096"]
        args, profile = apply_local_training_profile(argv, 24 * GIB)
        self.assertEqual(args[args.index("--batch-size") + 1], "1")
        self.assertEqual(args[args.index("--max-seq-length") + 1], "1024")
        self.assertIn("--grad-checkpoint", args)
        self.assertEqual(profile["max_seq_length"], 1024)

    def test_cpt_24_gib_gets_more_conservative_512_context(self):
        argv = ["cpt_train.py", "--batch-size", "1", "--max-seq-length", "4096"]
        args, profile = apply_local_training_profile(argv, 24 * GIB)
        self.assertEqual(args[args.index("--max-seq-length") + 1], "512")
        self.assertTrue(profile["gradient_checkpointing"])
        self.assertEqual(profile["target"], "cpt")

    def test_cpt_16_gib_gets_256_context(self):
        argv = ["cpt_train.py", "--max-seq-length", "2048"]
        args, _ = apply_local_training_profile(argv, 16 * GIB)
        self.assertEqual(args[args.index("--max-seq-length") + 1], "256")

    def test_vision_training_does_not_receive_unsupported_flags(self):
        argv = ["-m", "mlx_vlm.train", "--batch-size", "4"]
        args, _ = apply_local_training_profile(argv, 24 * GIB)
        self.assertEqual(args[args.index("--batch-size") + 1], "1")
        self.assertNotIn("--grad-checkpoint", args)
        self.assertNotIn("--max-seq-length", args)

    def test_available_ram_pressure_reduces_cpt_context_before_loading(self):
        argv = ["cpt_train.py", "--max-seq-length", "4096"]
        args, profile = apply_local_training_profile(argv, 64 * GIB, 5 * GIB)
        self.assertEqual(args[args.index("--max-seq-length") + 1], "256")
        self.assertIn("available_memory_gb", profile)
        self.assertIn("context_limit_reason", profile)

    def test_available_ram_headroom_allows_a_larger_cpt_context(self):
        argv = ["cpt_train.py", "--max-seq-length", "4096"]
        args, _ = apply_local_training_profile(argv, 64 * GIB, 10 * GIB)
        self.assertEqual(args[args.index("--max-seq-length") + 1], "1024")

    def test_duplicate_training_options_and_checkpoints_are_normalized(self):
        argv = ["cpt_train.py", "--batch-size", "4", "--batch-size=8",
                "--grad-checkpoint", "--grad-checkpoint"]
        args, _ = apply_local_training_profile(argv, 24 * GIB)
        self.assertEqual(args.count("--grad-checkpoint"), 1)
        self.assertNotIn("--batch-size=8", args)

    def test_larger_machine_preserves_requested_batch_and_context(self):
        argv = ["-m", "mlx_lm", "lora", "--batch-size", "4", "--max-seq-length", "4096"]
        args, _ = apply_local_training_profile(argv, 64 * GIB)
        self.assertEqual(args[args.index("--batch-size") + 1], "4")
        self.assertEqual(args[args.index("--max-seq-length") + 1], "4096")


if __name__ == "__main__":
    unittest.main()

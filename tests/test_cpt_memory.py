"""Memory profile tests for CPT. No MLX installation required."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cpt_memory import low_memory_profile


class LowMemoryProfileTests(unittest.TestCase):
    def test_defaults_to_single_batch_one_k_context_and_checkpointing(self):
        args = low_memory_profile(["--model", "example/model"])
        self.assertEqual(args[args.index("--batch-size") + 1], "1")
        self.assertEqual(args[args.index("--max-seq-length") + 1], "1024")
        self.assertIn("--grad-checkpoint", args)

    def test_overrides_requested_batch_but_preserves_context(self):
        args = low_memory_profile(["--batch-size", "8", "--max-seq-length", "4096"])
        self.assertEqual(args[args.index("--batch-size") + 1], "1")
        self.assertEqual(args[args.index("--max-seq-length") + 1], "4096")
        self.assertEqual(args.count("--grad-checkpoint"), 1)

    def test_supports_equals_style_arguments(self):
        args = low_memory_profile(["--batch-size=4", "--max-seq-length=2048"])
        self.assertIn("--batch-size=1", args)
        self.assertIn("--max-seq-length=2048", args)
        self.assertIn("--grad-checkpoint", args)

    def test_duplicate_options_are_normalized(self):
        args = low_memory_profile([
            "--batch-size", "4", "--batch-size=8",
            "--max-seq-length", "2048", "--max-seq-length=4096",
        ])
        self.assertEqual(args.count("--batch-size"), 1)
        self.assertEqual(args.count("--batch-size=1"), 1)
        self.assertNotIn("--batch-size=8", args)
        self.assertEqual(args.count("--max-seq-length"), 1)


if __name__ == "__main__":
    unittest.main()

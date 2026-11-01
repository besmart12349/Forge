"""CPT row fitting: no row may exceed the context budget, and no words may be lost. Offline, no MLX needed."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cpt_data import refit_jsonl, split_point, split_to_budget  # noqa: E402


def words(text):
    return len(text.split())


class SplitToBudgetTests(unittest.TestCase):
    def test_short_text_is_kept_whole(self):
        self.assertEqual(split_to_budget("a short line", words, 10), ["a short line"])

    def test_long_text_is_split_within_budget_and_keeps_every_word(self):
        text = " ".join(f"w{i}" for i in range(500))
        pieces = split_to_budget(text, words, 40)
        self.assertTrue(all(words(p) <= 40 for p in pieces))
        self.assertEqual(" ".join(pieces).split(), text.split())

    def test_unbroken_string_still_terminates(self):
        pieces = split_to_budget("x" * 300, lambda t: len(t) // 4 + 1, 20)
        self.assertTrue(all(len(p) // 4 + 1 <= 20 or len(p) < 2 for p in pieces))
        self.assertEqual("".join(pieces), "x" * 300)

    def test_empty_text_yields_nothing(self):
        self.assertEqual(split_to_budget("   ", words, 10), [])

    def test_split_point_prefers_a_nearby_space(self):
        text = "alpha beta gamma delta"
        cut = split_point(text)
        self.assertEqual(text[cut], " ")


class RefitJsonlTests(unittest.TestCase):
    def test_rewrites_file_so_every_row_fits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            rows = [{"text": "short"}, {"text": " ".join(["long"] * 120)}]
            path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            before, after = refit_jsonl(path, words, 30)
            self.assertEqual(before, 2)
            self.assertGreater(after, 2)
            out = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(words(r["text"]) <= 30 for r in out))
            self.assertEqual(sum(words(r["text"]) for r in out), 1 + 120)
            self.assertFalse(path.with_suffix(".jsonl.tmp").exists())


if __name__ == "__main__":
    unittest.main()

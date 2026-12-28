"""Offline tests for streaming CPT train/validation splits (cpt_data.write_cpt_split_streams)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpt_data import write_cpt_split_streams  # noqa: E402


def _render(row, _index):
    return row["text"]


class CptSplitStreamTests(unittest.TestCase):
    def _source(self, folder, rows):
        path = folder / "train.jsonl"
        path.write_text("".join(json.dumps({"text": "document number %d " % i * 3}) + "\n" for i in range(rows)),
                        encoding="utf-8")
        return path

    def test_split_writes_both_files_and_counts_match(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = self._source(folder, 20)
            train, valid = folder / "out" / "train.jsonl", folder / "out" / "valid.jsonl"
            train_chunks, valid_chunks = write_cpt_split_streams([source], train, valid, _render, 64, 0.2, 7)
            self.assertEqual(len(valid.read_text().splitlines()), valid_chunks)
            self.assertEqual(len(train.read_text().splitlines()), train_chunks)
            self.assertGreaterEqual(valid_chunks, 1)
            self.assertGreaterEqual(train_chunks, 1)
            # No temporary files left behind.
            self.assertEqual(sorted(p.name for p in (folder / "out").iterdir()), ["train.jsonl", "valid.jsonl"])

    def test_split_is_reproducible_for_the_same_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = self._source(folder, 30)
            first = write_cpt_split_streams([source], folder / "a.jsonl", folder / "av.jsonl", _render, 64, 0.25, 3)
            second = write_cpt_split_streams([source], folder / "b.jsonl", folder / "bv.jsonl", _render, 64, 0.25, 3)
            self.assertEqual(first, second)
            self.assertEqual((folder / "av.jsonl").read_text(), (folder / "bv.jsonl").read_text())

    def test_too_few_rows_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = self._source(folder, 5)
            with self.assertRaisesRegex(ValueError, "at least 10"):
                write_cpt_split_streams([source], folder / "t.jsonl", folder / "v.jsonl", _render, 64, 0.2, 1)


if __name__ == "__main__":
    unittest.main()

"""CPT row fitting: no row may exceed the context budget, and no words may be lost. Offline, no MLX needed."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cpt_data import (  # noqa: E402
    iter_character_chunks, iter_split_to_budget, refit_jsonl, split_point,
    split_to_budget, write_cpt_jsonl_stream,
)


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

    def test_invalid_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            split_to_budget("text", words, 0)

    def test_single_token_over_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            split_to_budget("x", lambda _: 2, 1)

    def test_many_chunks_do_not_use_recursive_stack(self):
        text = " ".join(["word"] * 12000)
        pieces = split_to_budget(text, words, 10)
        self.assertTrue(all(words(piece) <= 10 for piece in pieces))
        self.assertEqual(" ".join(pieces).split(), text.split())


    def test_streaming_splitter_preserves_order_and_respects_budget(self):
        text = " ".join(f"token{i}" for i in range(350))
        pieces = list(iter_split_to_budget(text, words, 37))
        self.assertTrue(all(words(piece) <= 37 for piece in pieces))
        self.assertEqual(" ".join(pieces).split(), text.split())

    def test_splitter_preserves_exact_internal_whitespace(self):
        text = "alpha  beta\\ngamma\\tdelta " * 70
        pieces = list(iter_split_to_budget(text, lambda value: len(value), 73))
        self.assertEqual("".join(pieces), text.strip())

    def test_character_chunker_preserves_all_interior_separators(self):
        text = ("alpha beta\\ngamma\\tdelta " * 100).strip()
        self.assertEqual("".join(iter_character_chunks(text, 256)), text)

    def test_split_point_prefers_a_nearby_space(self):
        text = "alpha beta gamma delta"
        cut = split_point(text)
        self.assertEqual(text[cut], " ")


class RefitJsonlTests(unittest.TestCase):
    def test_rejects_non_text_rows_without_overwriting_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            original = json.dumps({"messages": [{"role": "user", "content": "hello"}]}) + "\n"
            path.write_text(original, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "string 'text' field"):
                refit_jsonl(path, words, 10)
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_rejects_malformed_json_with_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text("{bad json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "train.jsonl:1"):
                refit_jsonl(path, words, 10)

    def test_rejects_empty_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text('{"text": "   "}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty"):
                refit_jsonl(path, words, 10)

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


class StreamingPreparationTests(unittest.TestCase):
    def test_rejects_non_positive_or_invalid_sequence_length_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target = root / "source.jsonl", root / "train.jsonl"
            source.write_text('{"text":"valid"}\\n', encoding="utf-8")
            target.write_text('{"text":"previous"}\\n', encoding="utf-8")
            for invalid in (0, -1, "not-a-number", None, True):
                with self.subTest(max_seq_length=invalid):
                    with self.assertRaisesRegex(ValueError, "positive integer"):
                        write_cpt_jsonl_stream([source], target, lambda row, _: row["text"], invalid)
                    self.assertEqual(target.read_text(encoding="utf-8"), '{"text":"previous"}\\n')
                    self.assertEqual(list(root.glob("train.jsonl.*.tmp")), [])

    def test_streams_multiple_sources_to_valid_run_local_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second, target = root / "a.jsonl", root / "b.jsonl", root / "train.jsonl"
            rows_a = [{"text": "alpha " * 90}, {"text": "beta gamma"}]
            rows_b = [{"text": "delta " * 90}]
            first.write_text("".join(json.dumps(row) + "\n" for row in rows_a), encoding="utf-8")
            second.write_text("".join(json.dumps(row) + "\n" for row in rows_b), encoding="utf-8")
            source_rows, chunks = write_cpt_jsonl_stream(
                [first, second], target, lambda row, _: row["text"], 128
            )
            prepared = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(source_rows, 3)
            self.assertEqual(chunks, len(prepared))
            self.assertGreater(chunks, source_rows)
            self.assertTrue(all(isinstance(row.get("text"), str) and row["text"] for row in prepared))
            self.assertEqual(
                " ".join(row["text"] for row in prepared).split(),
                " ".join(row["text"] for row in rows_a + rows_b).split(),
            )

    def test_streaming_preparation_reports_missing_source_without_overwriting_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "train.jsonl"
            target.write_text('{"text":"previous"}\n', encoding="utf-8")
            missing = root / "missing-source.jsonl"
            with self.assertRaisesRegex(ValueError, "CPT source dataset is missing: missing-source.jsonl"):
                write_cpt_jsonl_stream([missing], target, lambda row, _: row["text"], 128)
            self.assertEqual(target.read_text(encoding="utf-8"), '{"text":"previous"}\n')
            self.assertEqual(list(root.glob("train.jsonl.*.tmp")), [])

    def test_streaming_preparation_is_atomic_on_malformed_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target = root / "bad.jsonl", root / "train.jsonl"
            source.write_text('{"text":"good"}\n{bad json}\n', encoding="utf-8")
            target.write_text('{"text":"previous"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bad.jsonl:2"):
                write_cpt_jsonl_stream([source], target, lambda row, _: row["text"], 128)
            self.assertEqual(target.read_text(encoding="utf-8"), '{"text":"previous"}\n')
            self.assertEqual(list(root.glob("train.jsonl.*.tmp")), [])


if __name__ == "__main__":
    unittest.main()

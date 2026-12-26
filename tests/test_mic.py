import json
import tempfile
import unittest
from pathlib import Path

from mic import classify_text, normalize_document, prepare_mic_corpus


class MicTests(unittest.TestCase):
    def test_classifies_known_topics(self):
        self.assertEqual(classify_text("Aircraft runway pilot aviation aerodynamics"), "aviation")
        self.assertEqual(classify_text("Python function algorithm compiler code"), "programming")
        self.assertEqual(classify_text("A completely unrelated sentence."), "general")

    def test_normalizes_whitespace_without_changing_words(self):
        self.assertEqual(normalize_document("  aircraft\\n  runway\\t pilot  "), "aircraft runway pilot")

    def test_streams_deduplicates_and_interleaves_clusters_without_kernel_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_a = root / "source-a.jsonl"
            source_b = root / "source-b.jsonl"
            source_a.write_text(
                json.dumps({"text": "Aircraft runway pilot aviation aerodynamics"}) + "\\n" +
                json.dumps({"text": "Python function algorithm compiler code"}) + "\\n",
                encoding="utf-8",
            )
            source_b.write_text(
                json.dumps({"text": "  Aircraft   runway pilot aviation aerodynamics  "}) + "\\n" +
                json.dumps({"text": "A completely unrelated sentence."}) + "\\n",
                encoding="utf-8",
            )
            out = root / "run" / "train.jsonl"
            manifest = prepare_mic_corpus(
                [source_a, source_b], out, lambda row, index: row["text"], 512
            )
            rows = [json.loads(line)["text"] for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 3)
            self.assertEqual(manifest["format"], "forge-mic-v2")
            self.assertEqual(manifest["training_method"], "MIC")
            self.assertFalse(manifest["kernel_weights_loaded"])
            self.assertEqual(manifest["initialization"], "random")
            self.assertEqual(manifest["source_rows"], 4)
            self.assertEqual(manifest["unique_documents"], 3)
            self.assertEqual(manifest["duplicate_documents_removed"], 1)
            self.assertEqual(manifest["clusters"]["aviation"], 1)
            self.assertEqual(manifest["clusters"]["programming"], 1)
            self.assertEqual(manifest["clusters"]["general"], 1)
            self.assertFalse((out.parent / "mic-dedupe").exists())


if __name__ == "__main__":
    unittest.main()

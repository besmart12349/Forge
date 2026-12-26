import json
import tempfile
import unittest
from pathlib import Path

from mic import classify_text, prepare_mic_corpus


class MicTests(unittest.TestCase):
    def test_classifies_known_topics(self):
        self.assertEqual(classify_text("Aircraft runway pilot aviation aerodynamics"), "aviation")
        self.assertEqual(classify_text("Python function algorithm compiler code"), "programming")
        self.assertEqual(classify_text("A completely unrelated sentence."), "general")

    def test_streams_and_interleaves_clusters_without_kernel_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.jsonl"
            source.write_text(
                json.dumps({"text": "Aircraft runway pilot aviation aerodynamics"}) + "\n" +
                json.dumps({"text": "Python function algorithm compiler code"}) + "\n",
                encoding="utf-8",
            )
            out = root / "run" / "train.jsonl"
            manifest = prepare_mic_corpus(
                [source], out, lambda row, index: row["text"], 512
            )
            rows = [json.loads(line)["text"] for line in out.read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(manifest["training_method"], "MIC")
            self.assertFalse(manifest["kernel_weights_loaded"])
            self.assertEqual(manifest["initialization"], "random")
            self.assertEqual(manifest["clusters"]["aviation"], 1)
            self.assertEqual(manifest["clusters"]["programming"], 1)


if __name__ == "__main__":
    unittest.main()

"""Offline tests for Forge's expanded dataset import formats."""
import gzip
import tempfile
import unittest
import zipfile
from pathlib import Path
from dataset_ingest import csv_dicts, dataset_suffix, document_text, json_rows, normalize_training_row


class DatasetSchemaTests(unittest.TestCase):
    def test_sharegpt(self):
        row = normalize_training_row({"conversations": [
            {"from": "human", "value": "Question"}, {"from": "gpt", "value": "Answer"}
        ]})
        self.assertEqual(row["messages"], [
            {"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}
        ])

    def test_message_role_aliases(self):
        row = normalize_training_row({"messages": [
            {"role": "human", "text": "Hi"}, {"role": "gpt", "content": "Hello"}
        ]})
        self.assertEqual(row["messages"][0], {"role": "user", "content": "Hi"})
        self.assertEqual(row["messages"][1]["role"], "assistant")

    def test_alpaca_and_dolly(self):
        row = normalize_training_row({"instruction": "Summarize.", "input": "Source.", "output": "Summary."})
        self.assertEqual(row, {"prompt": "Summarize.\n\nInput:\nSource.", "completion": "Summary."})
        dolly = normalize_training_row({"instruction": "Explain.", "context": "Background.", "response": "Details."})
        self.assertIn("Background.", dolly["prompt"])

    def test_question_answer_and_input_output(self):
        self.assertEqual(normalize_training_row({"question": "Q", "answer": "A"}),
                         {"prompt": "Q", "completion": "A"})
        self.assertEqual(normalize_training_row({"input": "Q", "output": "A"}),
                         {"prompt": "Q", "completion": "A"})

    def test_csv_serialized_messages(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.csv"
            path.write_text('messages\n"[{""role"": ""human"", ""content"": ""Hi""}, {""role"": ""gpt"", ""content"": ""Hello""}]"\n')
            row = next(csv_dicts(path))
        self.assertEqual(row["messages"][1]["role"], "assistant")

    def test_preference_data_is_not_misread_as_sft(self):
        with self.assertRaisesRegex(ValueError, "DPO/preference"):
            normalize_training_row({"prompt": "Q", "chosen": "A", "rejected": "B"})

    def test_json_wrappers(self):
        rows = list(json_rows({"train": [{"instruction": "Q", "output": "A"}]}))
        self.assertEqual(rows[0], {"prompt": "Q", "completion": "A"})


class DocumentImportTests(unittest.TestCase):
    def test_gzip_document(self):
        self.assertEqual(dataset_suffix("corpus.JSONL.GZ"), ".jsonl.gz")
        self.assertEqual(dataset_suffix("notes.md.gz"), ".md.gz")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "notes.gz"
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write("# Heading\nUseful content.")
            self.assertIn("Useful content.", document_text(path, ".md", compressed=True))

    def test_html_strips_script_and_style(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "page.html"
            path.write_text("<style>.x{}</style><script>do_not_train()</script><h1>Title</h1><p>Useful &amp; readable.</p>")
            text = document_text(path, ".html")
        self.assertIn("Title", text)
        self.assertIn("Useful & readable.", text)
        self.assertNotIn("do_not_train", text)

    def test_docx_extraction(self):
        xml = b'<w:document xmlns:w="x"><w:body><w:p><w:r><w:t>Word text</w:t></w:r></w:p></w:body></w:document>'
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.docx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("word/document.xml", xml)
            self.assertEqual(document_text(path, ".docx"), "Word text")

    def test_pptx_slide_order(self):
        def slide(value):
            return ('<p:sld xmlns:p="p" xmlns:a="a"><p:sp><p:txBody><a:p><a:r><a:t>'
                    + value + '</a:t></a:r></a:p></p:txBody></p:sp></p:sld>')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "slides.pptx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("ppt/slides/slide2.xml", slide("Second"))
                archive.writestr("ppt/slides/slide1.xml", slide("First"))
            text = document_text(path, ".pptx")
        self.assertLess(text.index("First"), text.index("Second"))

    def test_empty_document_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "empty.html"
            path.write_text("<script>nothing</script>")
            with self.assertRaisesRegex(ValueError, "no extractable text"):
                document_text(path, ".html")


if __name__ == "__main__":
    unittest.main()

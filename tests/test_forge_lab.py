"""Regression tests for Forge Lab dataset and custom-benchmark helpers."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import forge_lab


def write_dataset(root: Path, dataset_id: str, name: str, rows: list[dict], fmt: str = "text") -> Path:
    folder = root / dataset_id
    folder.mkdir(parents=True)
    (folder / "train.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    (folder / "dataset.json").write_text(json.dumps({
        "id": dataset_id, "name": name, "examples": len(rows),
        "format": fmt, "file_format": "JSONL", "fields": list(rows[0]) if rows else [],
        "vision_rows": 0,
    }), encoding="utf-8")
    return folder


class ForgeLabDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_profile_counts_duplicates_and_short_rows(self):
        rows = [{"text": "A full training example that contains useful content."},
                {"text": "A full training example that contains useful content."},
                {"text": "tiny"}]
        write_dataset(self.root, "profile1", "profile.jsonl", rows)
        with patch.object(forge_lab.forge, "DATASETS", self.root):
            profile = forge_lab._profile("profile1")
        self.assertEqual(profile["scanned_examples"], 3)
        self.assertEqual(profile["duplicate_rows"], 1)
        self.assertEqual(profile["short_rows"], 1)
        self.assertGreaterEqual(profile["quality_score"], 0)
        self.assertLessEqual(profile["quality_score"], 100)

    def test_deduplication_creates_a_copy_and_preserves_source(self):
        rows = [{"text": "duplicate sample text"}, {"text": "duplicate sample text"}, {"text": "another sample"}]
        write_dataset(self.root, "source1", "source.jsonl", rows)
        with patch.object(forge_lab.forge, "DATASETS", self.root):
            result = forge_lab.deduplicate_dataset("source1")
        self.assertEqual(result["removed"], 1)
        self.assertEqual(result["kept"], 2)
        original = (self.root / "source1" / "train.jsonl").read_text(encoding="utf-8").splitlines()
        copied = (self.root / result["dataset"]["id"] / "train.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(original), 3)
        self.assertEqual(len(copied), 2)
        self.assertEqual(json.loads((self.root / result["dataset"]["id"] / "dataset.json").read_text())["deduplicated_from"], "source1")

    def test_weighted_mixture_uses_source_weights_and_is_new_data(self):
        first = [{"text": "source A row " + str(i)} for i in range(10)]
        second = [{"text": "source B row " + str(i)} for i in range(10)]
        write_dataset(self.root, "sourceA", "A.jsonl", first)
        write_dataset(self.root, "sourceB", "B.jsonl", second)
        body = forge_lab.DatasetMixRequest(
            items=[
                forge_lab.DatasetMixItem(dataset_id="sourceA", weight=2),
                forge_lab.DatasetMixItem(dataset_id="sourceB", weight=1),
            ],
            rows=9, training_mode="sft", seed=42, name="Weighted test mix",
        )
        with patch.object(forge_lab.forge, "DATASETS", self.root):
            result = forge_lab.create_weighted_mix(body)
        mixed = [json.loads(line) for line in (self.root / result["dataset"]["id"] / "train.jsonl").read_text().splitlines()]
        a_count = sum(1 for row in mixed if row["text"].startswith("source A"))
        b_count = sum(1 for row in mixed if row["text"].startswith("source B"))
        self.assertEqual(len(mixed), 9)
        self.assertEqual(a_count, 6)
        self.assertEqual(b_count, 3)
        self.assertTrue((self.root / "sourceA" / "train.jsonl").is_file())
        self.assertEqual(result["dataset"]["mix_seed"], 42)

    def test_mixture_rejects_vision_sources_to_preserve_image_references(self):
        write_dataset(self.root, "visionA", "vision.zip", [{"text": "text", "image": "image.png"}])
        write_dataset(self.root, "visionB", "vision2.zip", [{"text": "text", "image": "image.png"}])
        for dataset_id in ("visionA", "visionB"):
            meta_path = self.root / dataset_id / "dataset.json"
            meta = json.loads(meta_path.read_text())
            meta["vision_rows"] = 1
            meta_path.write_text(json.dumps(meta))
        body = forge_lab.DatasetMixRequest(items=[
            forge_lab.DatasetMixItem(dataset_id="visionA"),
            forge_lab.DatasetMixItem(dataset_id="visionB"),
        ])
        with patch.object(forge_lab.forge, "DATASETS", self.root):
            with self.assertRaises(Exception):
                forge_lab.create_weighted_mix(body)


class ForgeLabBenchmarkTests(unittest.TestCase):
    def test_custom_benchmark_definition_is_saved(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(forge_lab, "CUSTOM_BENCHMARKS", Path(temp)):
                result = forge_lab.create_custom_benchmark(forge_lab.CustomBenchmarkCreate(
                    name="Arithmetic smoke test",
                    description="Simple exact-answer checks.",
                    items=[
                        forge_lab.CustomBenchmarkItem(prompt="What is 2 + 2?", expected="4"),
                        forge_lab.CustomBenchmarkItem(prompt="What is 3 + 3?", expected="6"),
                    ],
                ))
                record = json.loads((Path(temp) / (result["id"] + ".json")).read_text())
                self.assertEqual(result["item_count"], 2)
                self.assertEqual(record["scoring"], "Case-insensitive exact match after whitespace normalization.")
                self.assertEqual(len(record["items"]), 2)


if __name__ == "__main__":
    unittest.main()

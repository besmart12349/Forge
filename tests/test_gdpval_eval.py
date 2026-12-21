import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class GDPvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load("gdpval_eval")

    def test_normalizes_task_and_filters_mature_tasks(self):
        rows = [
            {"id": "task-1", "prompt": "Create a report", "rubric": "Clear",
             "sector": "Finance", "occupation": "Accountant",
             "reference_files": ["book.xlsx"]},
            {"task_id": "task-2", "task_prompt": "Write a plan",
             "criteria": "Complete", "sexual_content": True},
        ]
        tasks = [self.mod.normalize_task(row, i) for i, row in enumerate(rows)]
        filtered = self.mod.filter_tasks(tasks, True)
        self.assertEqual(filtered["included_count"], 1)
        self.assertEqual(filtered["excluded_count"], 1)
        self.assertEqual(filtered["excluded_task_ids"], ["task-2"])
        self.assertEqual(filtered["tasks"][0]["task_id"], "task-1")

    def test_exports_json_and_csv_with_transparent_denominators(self):
        result = {
            "benchmark": "gdpval", "dataset_revision": "a" * 40,
            "public_subset_task_count": 220, "full_research_task_count": 1320,
            "total": 2, "completed": 1, "skipped": 1, "errors": 0,
            "results": [
                {"task_id": "1", "sector": "Finance", "occupation": "A",
                 "status": "completed", "artifact": "/tmp/a.md", "grading_status": "human_review_required"},
                {"task_id": "2", "sector": "Health", "occupation": "B",
                 "status": "missing_assets", "missing_assets": ["b.pdf"], "grading_status": "unavailable"},
            ],
        }
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            json_path = folder / "result.json"
            csv_path = folder / "result.csv"
            self.mod.export_gdpval_json(result, json_path)
            self.mod.export_gdpval_csv(result, csv_path)
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["completed"], 1)
            with csv_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["status"], "missing_assets")

    def test_offline_requires_cached_pinned_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, "offline"):
                self.mod.resolve_revision(Path(temp), offline=True)

    def test_run_reports_missing_assets_without_silent_omission(self):
        mod = self.mod
        loaded = {
            "tasks": [{
                "task_id": "missing-1", "prompt": "Create it", "rubric": "Pass",
                "sector": "Retail", "occupation": "Manager", "attachments": ["input.xlsx"],
                "attachment_status": {"input.xlsx": "missing"}, "raw": {},
                "safety_filtered": False,
            }],
            "revision": "a" * 40,
            "missing_assets": [{"task_id": "missing-1", "attachment": "input.xlsx"}],
            "public_subset_declared": True,
        }
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp) / "cache"
            folder = Path(temp) / "run"
            folder.mkdir()
            original = mod.load_gdpval_tasks
            mod.load_gdpval_tasks = lambda *_args, **_kwargs: loaded
            try:
                result = mod.run_gdpval_tasks(
                    {"model": "test", "runtime": "stub", "exclude_mature": True},
                    folder,
                    lambda _messages, _tokens: "unused",
                    cache,
                )
            finally:
                mod.load_gdpval_tasks = original
            self.assertEqual(result["skipped"], 1)
            self.assertEqual(result["completed"], 0)
            self.assertEqual(result["results"][0]["status"], "missing_assets")
            self.assertEqual(result["grading_status"], "human_review_required")


    def test_resolves_reference_assets_safely_and_rejects_parent_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            nested = root / "references"
            nested.mkdir()
            asset = nested / "brief.txt"
            asset.write_text("Revenue increased by 12 percent.", encoding="utf-8")
            path, status = self.mod._resolve_snapshot_attachment(root, "references/brief.txt")
            self.assertEqual(status, "present")
            self.assertEqual(path, asset.resolve())
            path, status = self.mod._resolve_snapshot_attachment(root, "../outside.txt")
            self.assertIsNone(path)
            self.assertEqual(status, "unsafe_path")

    def test_reference_text_is_extracted_for_the_model_prompt(self):
        mod = self.mod
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = root / "snapshot"
            snapshot.mkdir()
            asset = snapshot / "brief.txt"
            asset.write_text("Confidential input: quarterly revenue was 12 percent higher.", encoding="utf-8")
            path, status = mod._resolve_snapshot_attachment(snapshot, "brief.txt")
            self.assertEqual(status, "present")
            loaded = {
                "tasks": [{
                    "task_id": "reference-1", "prompt": "Summarize the business result.",
                    "rubric": "Use accurate figures.", "sector": "Finance",
                    "occupation": "Analyst", "attachments": ["brief.txt"],
                    "attachment_status": {"brief.txt": "present"},
                    "attachment_paths": {"brief.txt": str(path)},
                    "raw": {}, "safety_filtered": False,
                }],
                "revision": "b" * 40, "snapshot": str(snapshot),
                "missing_assets": [], "public_subset_declared": False,
            }
            original = mod.load_gdpval_tasks
            mod.load_gdpval_tasks = lambda *_args, **_kwargs: loaded
            prompts = []
            try:
                result = mod.run_gdpval_tasks(
                    {"model": "test", "runtime": "stub", "exclude_mature": True},
                    root / "run",
                    lambda messages, _tokens: prompts.append(messages[0]["content"]) or "A short report.",
                    root / "cache",
                )
            finally:
                mod.load_gdpval_tasks = original

            self.assertEqual(result["completed"], 1)
            self.assertIn("quarterly revenue was 12 percent higher", prompts[0])
            self.assertIn("brief.txt", result["results"][0]["reference_files_used"])
            self.assertEqual(result["results"][0]["grading_status"], "human_review_required")

    def test_binary_reference_without_text_extractor_is_reported_not_ignored(self):
        mod = self.mod
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = root / "snapshot"
            snapshot.mkdir()
            asset = snapshot / "diagram.png"
            asset.write_bytes(b"not-a-real-image")
            task = {
                "attachments": ["diagram.png"],
                "attachment_status": {"diagram.png": "present"},
                "attachment_paths": {"diagram.png": str(asset)},
            }
            text, included, unavailable = mod._reference_context(task, snapshot)
            self.assertEqual(text, "")
            self.assertEqual(included, [])
            self.assertEqual(unavailable[0]["reason"], "unsupported_format")


    def test_extracts_spreadsheet_reference_values(self):
        import zipfile

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "finance.xlsx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(
                    "xl/sharedStrings.xml",
                    '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<si><t>Department</t></si><si><t>Revenue</t></si><si><t>Finance</t></si></sst>',
                )
                archive.writestr(
                    "xl/worksheets/sheet1.xml",
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
                    '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>42000</v></c></row>'
                    '</sheetData></worksheet>',
                )
            value, error = self.mod._extract_reference_text(path)
            self.assertIsNone(error)
            self.assertIn("Finance", value)
            self.assertIn("42000", value)

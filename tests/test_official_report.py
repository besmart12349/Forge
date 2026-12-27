"""Tests for Forge's hash-stamped benchmark report export."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("official_report", ROOT / "official_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class OfficialReportTests(unittest.TestCase):
    def test_install_tag_is_stable_and_anonymous(self):
        with tempfile.TemporaryDirectory() as temp:
            first = report.ensure_install_tag(Path(temp))
            second = report.ensure_install_tag(Path(temp))
            self.assertEqual(first, second)
            self.assertRegex(first, r"^FGU-[A-F0-9]{12}$")
            self.assertTrue((Path(temp) / "forge_identity.json").exists())

    def test_digest_is_deterministic_and_payload_sensitive(self):
        record = {"id": "abc123", "status": "completed", "score": 82.5}
        first = report.report_digest(record, "FGU-123456789ABC", "0.8.2")
        self.assertEqual(first, report.report_digest(record, "FGU-123456789ABC", "0.8.2"))
        self.assertNotEqual(first, report.report_digest(dict(record, score=83.0), "FGU-123456789ABC", "0.8.2"))

    @unittest.skipUnless(importlib.util.find_spec("reportlab"), "ReportLab is installed by Forge requirements")
    def test_pdf_contains_report_identity_and_score(self):
        from pypdf import PdfReader
        record = {
            "id": "abc123", "status": "completed", "benchmark": "boolq",
            "model": "test-model", "runtime": "stub", "created_at": "2026-01-01T00:00:00Z",
            "results": {"benchmark": "boolq", "name": "BoolQ", "score": 75.0, "correct": 3,
                        "total": 4, "scored_total": 4, "metric": "Accuracy", "dataset": "google/boolq",
                        "split": "validation", "ci95_low": 30.1, "ci95_high": 95.4},
        }
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "report.pdf"
            stamp = report.build_official_report(record, output, ROOT / "assets" / "forge-logo.png",
                                                 "FGU-123456789ABC", "0.8.2")
            self.assertTrue(output.is_file())
            self.assertEqual(output.read_bytes()[:5], b"%PDF-")
            self.assertEqual(len(stamp["sha256"]), 64)
            text = "\n".join(page.extract_text() or "" for page in PdfReader(str(output)).pages)
            self.assertIn("OFFICIAL BENCHMARK SCORE REPORT", text)
            self.assertIn("FGU-123456789ABC", text)
            self.assertIn("75.00%", text)
            self.assertIn(stamp["sha256"], text)
            self.assertIn("30.1 to 95.4", text)


if __name__ == "__main__":
    unittest.main()

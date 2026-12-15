from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from direct_export import prepare_ternary_mlx_working_path, run_mlx_convert


class DirectExportTests(unittest.TestCase):
    def test_rejects_existing_working_directory_without_modifying_it(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            output = root / "output"
            working = root / "working"
            source.mkdir()
            working.mkdir()
            sentinel = working / "keep.txt"
            sentinel.write_text("user data", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                prepare_ternary_mlx_working_path(source, output, working)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "user data")

    def test_rejects_working_directory_inside_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            working = source / "scratch"

            with self.assertRaisesRegex(ValueError, "separate from the source"):
                prepare_ternary_mlx_working_path(source, root / "output", working)

    def test_rejects_working_directory_that_contains_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "working" / "source"
            source.mkdir(parents=True)

            with self.assertRaisesRegex(ValueError, "separate from the source"):
                prepare_ternary_mlx_working_path(source, root / "output", root / "working")

    def test_rejects_output_inside_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()

            with self.assertRaisesRegex(ValueError, "output must be separate"):
                prepare_ternary_mlx_working_path(source, source / "output")

    def test_default_working_directory_is_a_new_sibling(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            output = root / "output"
            source.mkdir()

            working = prepare_ternary_mlx_working_path(source, output)

            self.assertEqual(working, (root / "output.mlx-source").resolve())
            self.assertFalse(working.exists())

    @patch("direct_export.subprocess.run")
    def test_dequantize_flag_is_passed_to_mlx_converter(self, run):
        run_mlx_convert(
            "/models/source",
            Path("/tmp/converted"),
            quantize=False,
            dequantize=True,
        )
        command = run.call_args.args[0]
        self.assertIn("--dequantize", command)
        self.assertNotIn("--quantize", command)

    @patch("direct_export.subprocess.run")
    def test_mlx_quantize_and_dequantize_are_mutually_exclusive(self, run):
        with self.assertRaisesRegex(ValueError, "not both"):
            run_mlx_convert(
                "/models/source",
                Path("/tmp/converted"),
                quantize=True,
                dequantize=True,
            )
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
"""Offline CLI tests for Forge direct exports."""
import unittest

from direct_export import parse_args


class DirectExportTests(unittest.TestCase):
    def test_parser_accepts_ternary_mlx_format(self):
        args = parse_args([
            "--model", "/tmp/model",
            "--source-id", "org/model",
            "--format", "ternary_mlx",
            "--save-path", "/tmp/bundle",
        ])
        self.assertEqual(args.format, "ternary_mlx")
        self.assertEqual(args.save_path, "/tmp/bundle")


if __name__ == "__main__":
    unittest.main()

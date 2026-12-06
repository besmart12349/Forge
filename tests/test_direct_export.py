from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from direct_export import run_mlx_convert


class DirectExportTests(unittest.TestCase):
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

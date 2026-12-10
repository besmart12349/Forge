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

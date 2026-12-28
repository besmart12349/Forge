"""Every script and asset that index.html references must be served by forge_app.

Run from the project root:  python3 -m unittest discover -s tests -v
"""
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

if not os.environ.get("FORGE_DATA_DIR"):  # never write test data into the real workspace
    os.environ["FORGE_DATA_DIR"] = tempfile.mkdtemp(prefix="forge-test-data-")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class AppAssetTests(unittest.TestCase):
    def test_every_referenced_script_is_served(self):
        import forge_app

        html = (ROOT / "index.html").read_text(encoding="utf-8")
        referenced = set(re.findall(r'<script src="/([^"]+\.js)"', html))
        served = set(forge_app._SCRIPTS)
        self.assertTrue(referenced, "index.html references no scripts")
        self.assertEqual(sorted(referenced - served), [], "referenced but not served by forge_app")

    def test_every_referenced_script_exists_on_disk(self):
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        for name in re.findall(r'<script src="/([^"]+\.js)"', html):
            self.assertTrue((ROOT / name).is_file(), name)

    def test_release_version_is_consistent(self):
        import json

        announcement = (ROOT / "update_announcement.js").read_text(encoding="utf-8")
        server = (ROOT / "server.py").read_text(encoding="utf-8")
        package = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
        plist = (ROOT / "packaging" / "macos" / "Info.plist").read_text(encoding="utf-8")
        self.assertIn('VERSION = "0.8.5"', announcement)
        self.assertIn('FORGE_VERSION = "0.8.5"', server)
        self.assertEqual(package["version"], "0.8.5")
        self.assertIn("<string>0.8.5</string>", plist)
        self.assertIn("Official benchmark reports", announcement)
        self.assertIn("Bug fixes and minor improvements", announcement)
        self.assertIn("macOS signing fix", announcement)
        self.assertIn('var MAJOR_VERSION = "0.8.1";', announcement)
        self.assertIn("Claude desktop MCP server: Claude can drive the local Forge app.", announcement)

    def test_logo_asset_is_served_and_small(self):
        logo = ROOT / "assets" / "forge-logo.png"
        self.assertTrue(logo.is_file())
        self.assertLess(logo.stat().st_size, 200_000)
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("C13CE61B-75EE-4901-84CF-B10FED205645.PNG", html)


if __name__ == "__main__":
    unittest.main()

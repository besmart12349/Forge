"""Durability tests for CPT atomic file replacement."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cpt_data import _fsync_parent_dir


class ParentDirectorySyncTests(unittest.TestCase):
    def test_syncs_parent_directory_when_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prepared.jsonl"
            with mock.patch("cpt_data.os.fsync") as sync:
                _fsync_parent_dir(path)
                sync.assert_called_once()

    def test_unsupported_directory_sync_is_best_effort(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prepared.jsonl"
            with mock.patch("cpt_data.os.fsync", side_effect=OSError("unsupported")):
                _fsync_parent_dir(path)  # Must not turn a successful replace into a failed run.


if __name__ == "__main__":
    unittest.main()

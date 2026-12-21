"""Regression tests for model-download progress accounting."""
import sys
import types
import unittest
from unittest.mock import patch

import server


class DownloadProgressTests(unittest.TestCase):
    def test_percent_is_bounded(self):
        self.assertEqual(server.download_percent(141, 96), 100)
        self.assertEqual(server.download_percent(48, 96), 50)

    def test_retried_file_is_not_counted_twice(self):
        class FakeTqdm:
            def __init__(self, *args, **kwargs):
                self.n = 0
                self.total = kwargs.get("total")
                self.desc = kwargs.get("desc", "")

            def update(self, amount=1):
                self.n += amount

        class FakeApi:
            def list_repo_tree(self, repo_id, recursive=True):
                return [types.SimpleNamespace(size=100)]

        def fake_snapshot_download(repo_id, tqdm_class):
            first = tqdm_class(total=100, desc="model.safetensors")
            first.update(80)
            # Simulate a retry/resume bar for the same file. Its progress
            # reaches the file's full size, so aggregate progress must be 100,
            # not 180.
            retry = tqdm_class(total=100, desc="model.safetensors")
            retry.update(100)
            return "/tmp/fake-model"

        fake_hub = types.ModuleType("huggingface_hub")
        fake_hub.HfApi = FakeApi
        fake_hub.snapshot_download = fake_snapshot_download
        fake_tqdm_module = types.ModuleType("tqdm")
        fake_tqdm_module.tqdm = FakeTqdm
        reports = []

        with patch.dict(sys.modules, {
            "huggingface_hub": fake_hub,
            "tqdm": fake_tqdm_module,
        }), patch.object(server, "_local_model_dir_is_complete", return_value=True):
            server._snapshot_download_model(
                "example/model",
                lambda downloaded, total, filename: reports.append((downloaded, total, filename)),
            )

        self.assertTrue(reports)
        self.assertEqual(reports[-1][0], 100)
        self.assertEqual(reports[-1][1], 100)
        self.assertLessEqual(reports[-1][0], reports[-1][1])


if __name__ == "__main__":
    unittest.main()

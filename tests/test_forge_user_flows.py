"""Offline regression coverage for the dataset upload and model search APIs."""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from unittest import mock

_DATA = tempfile.mkdtemp(prefix="forge-user-flow-test-")
os.environ["FORGE_DATA_DIR"] = _DATA

from fastapi.testclient import TestClient
import forge_app
import server


class ForgeUserFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(forge_app.app)

    def test_dataset_upload_through_forge_app(self):
        row = {"messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]}
        response = self.client.post(
            "/api/datasets",
            files={"file": ("training.jsonl", (json.dumps(row) + "\n").encode(), "application/jsonl")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["examples"], 1)
        listed = self.client.get("/api/datasets")
        self.assertEqual(listed.status_code, 200, listed.text)
        self.assertEqual(listed.json()["datasets"][0]["id"], response.json()["id"])

    def test_model_search_formats_hugging_face_results(self):
        payload = [{"id": "publisher/model", "downloads": 123, "pipeline_tag": "text-generation"}]

        class Reply(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *_):
                self.close()

        with mock.patch.object(server.urllib.request, "urlopen", return_value=Reply(json.dumps(payload).encode())) as urlopen:
            response = self.client.get("/api/hub/models", params={"q": "publisher/model"})

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["models"][0]["id"], "publisher/model")
        self.assertEqual(response.json()["models"][0]["downloads"], 123)
        self.assertIn("search=publisher%2Fmodel", urlopen.call_args.args[0].full_url)


if __name__ == "__main__":
    unittest.main()

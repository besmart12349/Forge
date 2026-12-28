"""Tests for forge_mcp.py. They use a mock Forge (httpx.MockTransport), so no app or MLX is needed."""
from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import forge_mcp  # noqa: E402


class FakeForge:
    """Records requests and returns canned answers."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/api/status":
            return httpx.Response(200, json={"ok": True})
        if path == "/openapi.json":
            return httpx.Response(200, json={"paths": {
                "/api/datasets": {"get": {"summary": "List datasets"}, "post": {"summary": "Upload dataset"}},
                "/api/jobs/{job_id}": {"get": {"summary": "Get job"}},
                "/api/update/apply": {"post": {"summary": "Apply update"}},
                "/": {"get": {"summary": "Home"}},
            }})
        if path == "/api/jobs/job-1/control":
            return httpx.Response(200, json={"status": "paused"})
        if path == "/api/jobs/job-2":
            return httpx.Response(200, json={"id": "job-2", "status": "completed", "logs": ["x" * 100]})
        if path == "/api/jobs/job-3":
            return httpx.Response(200, json={"id": "job-3", "status": "running"})
        if path == "/api/jobs":
            return httpx.Response(200, json={"jobs": ["y" * 200000]})
        if path == "/api/train":
            return httpx.Response(422, json={"detail": "dataset_id is required"})
        return httpx.Response(404, json={"detail": "not found"})


class ForgeMcpTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fake = FakeForge()
        forge_mcp._client = httpx.Client(
            base_url="http://forge.test",
            transport=httpx.MockTransport(self.fake.handler),
        )

    def tearDown(self) -> None:
        forge_mcp._client = None

    def test_read_call_needs_no_confirm(self) -> None:
        self.assertEqual(forge_mcp.forge_status(), {"ok": True})

    def test_write_without_confirm_is_refused_and_not_sent(self) -> None:
        with self.assertRaises(PermissionError):
            forge_mcp.call_forge("POST", "/api/train", body={"x": 1})
        self.assertEqual(self.fake.requests, [])

    def test_write_with_confirm_is_sent_and_error_is_readable(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "HTTP 422.*dataset_id is required"):
            forge_mcp.call_forge("POST", "/api/train", body={"x": 1}, confirm=True)
        sent = self.fake.requests[-1]
        self.assertEqual(sent.method, "POST")
        self.assertEqual(json.loads(sent.content), {"x": 1})

    def test_blocked_endpoints_never_reach_forge(self) -> None:
        for method, path in [("POST", "/api/update/apply"), ("POST", "/api/setup/install"),
                             ("POST", "/api/deps/install"), ("POST", "/api/compute/ssh-setup")]:
            with self.assertRaises(PermissionError):
                forge_mcp.call_forge(method, path, confirm=True)
        self.assertEqual(self.fake.requests, [])

    def test_paths_must_stay_under_api(self) -> None:
        for path in ["/", "/etc/passwd", "http://evil.test/api/x", "/api/../secret", "/api/x\nHost: y"]:
            with self.assertRaises(ValueError, msg=path):
                forge_mcp.call_forge("GET", path)
        self.assertEqual(self.fake.requests, [])

    def test_percent_encoded_paths_cannot_reach_blocked_routes(self) -> None:
        # %75 decodes to "u", so /api/%75pdate/ routes to /api/update/ on the server.
        for path in ["/api/%75pdate/apply", "/api/%2e%2e/update/x", "/api/%2E%2E/api/x", "/api/jobs%2F1"]:
            with self.assertRaises(ValueError, msg=path):
                forge_mcp.call_forge("POST", path, confirm=True)
        self.assertEqual(self.fake.requests, [])

    def test_blocklist_also_checks_decoded_form(self) -> None:
        with self.assertRaises(PermissionError):
            forge_mcp._check_blocked("POST", "/api/update/apply")
        with self.assertRaises(PermissionError):
            forge_mcp._check_blocked("POST", "/api/update%2Fapply")

    def test_unknown_method_rejected(self) -> None:
        with self.assertRaises(ValueError):
            forge_mcp.call_forge("TRACE", "/api/status")

    def test_routes_lists_and_filters_api_endpoints(self) -> None:
        all_routes = forge_mcp.forge_routes()
        self.assertIn("GET /api/datasets - List datasets", all_routes)
        self.assertNotIn("GET / - Home", all_routes)
        self.assertEqual(forge_mcp.forge_routes("upload"), ["POST /api/datasets - Upload dataset"])

    def test_pause_needs_no_confirm_but_cancel_does(self) -> None:
        self.assertEqual(forge_mcp.forge_control_job("job-1", "pause"), {"status": "paused"})
        self.assertEqual(json.loads(self.fake.requests[-1].content), {"action": "pause"})
        with self.assertRaises(PermissionError):
            forge_mcp.forge_control_job("job-1", "cancel")

    def test_large_responses_are_cut_and_say_so(self) -> None:
        old = forge_mcp.FORGE_MAX_CHARS
        forge_mcp.FORGE_MAX_CHARS = 1000
        try:
            result = forge_mcp.forge_list_jobs()
        finally:
            forge_mcp.FORGE_MAX_CHARS = old
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["preview"]), 1000)
        self.assertGreater(result["total_chars"], 1000)

    def test_wait_job_returns_terminal_state(self) -> None:
        result = forge_mcp.forge_wait_job("job-2", timeout_seconds=5, poll_seconds=1)
        self.assertFalse(result["timed_out"])
        self.assertEqual(result["job"]["status"], "completed")

    def test_wait_job_times_out_on_running_job(self) -> None:
        result = forge_mcp.forge_wait_job("job-3", timeout_seconds=1, poll_seconds=1)
        self.assertTrue(result["timed_out"])
        self.assertEqual(result["job"]["status"], "running")

    def test_control_rejects_unknown_action_and_bad_ids(self) -> None:
        with self.assertRaises(ValueError):
            forge_mcp.forge_control_job("job-1", "explode", confirm=True)
        for bad_id in ("../../etc", ".", ".."):
            with self.subTest(job_id=bad_id), self.assertRaises(ValueError):
                forge_mcp.forge_get_job(bad_id)
        self.assertEqual(self.fake.requests, [])

    def test_unreachable_forge_gives_a_clear_message(self) -> None:
        def refuse(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        forge_mcp._client = httpx.Client(base_url="http://forge.test",
                                         transport=httpx.MockTransport(refuse))
        with self.assertRaisesRegex(RuntimeError, "not reachable.*run_forge.command"):
            forge_mcp.forge_status()

    def test_screenshot_is_macos_only(self) -> None:
        if forge_mcp.platform.system() == "Darwin":
            self.skipTest("Runs only on non-macOS hosts")
        with self.assertRaisesRegex(RuntimeError, "only on macOS"):
            forge_mcp.forge_screenshot()

    def test_server_registers_expected_tools(self) -> None:
        names = {tool.name for tool in asyncio.run(forge_mcp.mcp.list_tools())}
        expected = {"forge_status", "forge_routes", "forge_call", "forge_list_jobs", "forge_get_job",
                    "forge_control_job", "forge_wait_job", "forge_start_training", "forge_start_export", "forge_screenshot"}
        self.assertTrue(expected <= names, expected - names)


if __name__ == "__main__":
    unittest.main()

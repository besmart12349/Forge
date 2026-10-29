"""Cloud and local-server engine tests, run against in-process mock servers (no internet needed)."""
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import engines  # noqa: E402

STATE = {"flaky_remaining": 0, "requests": []}


class MockHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        STATE["requests"].append(("GET", self.path, self.headers.get("Authorization")))
        if self.path == "/v1/models":
            if self.headers.get("Authorization") != "Bearer sk-test":
                return self._send(401, {"error": "invalid key"})
            return self._send(200, {"data": [{"id": "demo-model"}, {"id": "other"}]})
        if self.path == "/api/tags":
            return self._send(200, {"models": [{"name": "llama-local:latest"}]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        STATE["requests"].append(("POST", self.path, self.headers.get("Authorization")))
        if self.path == "/v1/chat/completions":
            if self.headers.get("Authorization") != "Bearer sk-test":
                return self._send(401, {"error": "invalid key"})
            if STATE["flaky_remaining"] > 0:
                STATE["flaky_remaining"] -= 1
                return self._send(503, {"error": "busy"})
            text = "OK" if "OK." in payload["messages"][-1]["content"] else "B"
            return self._send(200, {"choices": [{"message": {"content": text}}]})
        if self.path == "/api/chat":
            return self._send(200, {"message": {"role": "assistant", "content": "ollama says hi"}})
        self._send(404, {"error": "not found"})


class MockServers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        cls.base = "http://127.0.0.1:%d" % cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        STATE["flaky_remaining"] = 0
        STATE["requests"].clear()


class OpenAICompatibleTests(MockServers):
    def test_lists_models_with_key(self):
        engine = engines.OpenAICompatible(self.base, "demo-model", "sk-test")
        self.assertEqual(engine.list_models(), ["demo-model", "other"])

    def test_generate_returns_message(self):
        engine = engines.OpenAICompatible(self.base, "demo-model", "sk-test")
        out = engine.generate([{"role": "user", "content": "hi"}], max_tokens=5, temperature=0, top_p=1)
        self.assertEqual(out, "B")

    def test_bad_key_gives_actionable_error(self):
        engine = engines.OpenAICompatible(self.base, "demo-model", "wrong")
        with self.assertRaisesRegex(engines.EngineError, "HTTP 401.*Check the API key"):
            engine.list_models()

    def test_retries_transient_503_then_succeeds(self):
        STATE["flaky_remaining"] = 2
        engine = engines.OpenAICompatible(self.base, "demo-model", "sk-test")
        original_sleep = engines.time.sleep
        engines.time.sleep = lambda s: None
        try:
            out = engine.generate([{"role": "user", "content": "hi"}], max_tokens=5, temperature=0, top_p=1)
        finally:
            engines.time.sleep = original_sleep
        self.assertEqual(out, "B")
        self.assertEqual(sum(1 for r in STATE["requests"] if r[1] == "/v1/chat/completions"), 3)

    def test_unreachable_host_is_reported(self):
        engine = engines.OpenAICompatible("http://127.0.0.1:9", "m", None, timeout=2)
        original_sleep = engines.time.sleep
        engines.time.sleep = lambda s: None
        try:
            with self.assertRaisesRegex(engines.EngineError, "Could not reach"):
                engine.list_models()
        finally:
            engines.time.sleep = original_sleep

    def test_connection_test_reports_model_and_reply(self):
        result = engines.test_connection("openai_compatible", self.base, "demo-model", "sk-test", check_reply=True)
        self.assertTrue(result["ok"])
        self.assertTrue(result["model_listed"])
        self.assertEqual(result["model_count"], 2)
        self.assertEqual(result["reply"], "OK")
        self.assertNotIn("sk-test", json.dumps(result))  # the key is never echoed back

    def test_endpoint_with_credentials_is_rejected(self):
        with self.assertRaises(ValueError):
            engines.validate_endpoint("https://user:pw@example.com/v1")
        with self.assertRaises(ValueError):
            engines.validate_endpoint("ftp://example.com")


class OllamaTests(MockServers):
    def test_untagged_model_matches_latest_tag(self):
        result = engines.test_connection("ollama", self.base, "llama-local", None, check_reply=False)
        self.assertTrue(result["model_listed"])

    def test_lists_models(self):
        self.assertEqual(engines.Ollama(self.base, "llama-local").list_models(), ["llama-local:latest"])

    def test_generates_through_chat_api(self):
        out = engines.Ollama(self.base, "llama-local").generate([{"role": "user", "content": "hi"}], max_tokens=5, temperature=0, top_p=1)
        self.assertEqual(out, "ollama says hi")
        self.assertIn(("POST", "/api/chat", None), STATE["requests"])


class EvaluatorTests(MockServers):
    """Runs the real evaluator main() through a cloud endpoint. Only the dataset download is stubbed."""

    def test_arc_scores_through_cloud_endpoint(self):
        import io
        import contextlib
        import benchmark_eval

        rows = [
            {"question": "Q%d" % i, "choices": {"label": ["A", "B", "C", "D"], "text": ["a", "b", "c", "d"]}, "answerKey": "B"}
            for i in range(4)
        ]
        import shutil
        import tempfile
        # Write into a temp folder: the evaluator also writes predictions.jsonl beside the output.
        workdir = Path(tempfile.mkdtemp(prefix="forge-evaluator-test-"))
        output = workdir / "evaluation.json"
        request = {"id": "t1", "benchmark": "arc_challenge", "model": "demo-model", "runtime": "openai_compatible",
                   "endpoint": self.base, "api_key": "sk-test", "max_samples": 4, "cost_limit": 0.5, "output": str(output)}
        original_loader = benchmark_eval.load_examples
        benchmark_eval.load_examples = lambda benchmark, limit: rows[:limit]
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer), unittest_patch_stdin(json.dumps(request)):
                code = benchmark_eval.main()
            self.assertEqual(code, 0)
            result = json.loads(output.read_text())
            self.assertEqual(result["score"], 100.0)
            self.assertEqual(result["correct"], 4)
            self.assertEqual(result["runtime"], "openai_compatible")
            self.assertIn("FORGE_RESULT", buffer.getvalue())
            self.assertTrue((workdir / "predictions.jsonl").exists())
        finally:
            benchmark_eval.load_examples = original_loader
            shutil.rmtree(workdir, ignore_errors=True)


import contextlib  # noqa: E402


@contextlib.contextmanager
def unittest_patch_stdin(text):
    import io
    original = sys.stdin
    sys.stdin = io.StringIO(text)
    try:
        yield
    finally:
        sys.stdin = original


if __name__ == "__main__":
    unittest.main()

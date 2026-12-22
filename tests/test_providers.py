from __future__ import annotations

import os
import io
import json
import urllib.error
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from persistent.providers import (
    ProviderClient,
    ProviderError,
    ProviderRegistry,
    parse_prompted_action,
    validate_profile,
)


def profile(**changes):
    base = {
        "id": "compatible-test",
        "name": "Test OpenAI-compatible endpoint",
        "type": "openai_compatible",
        "base_url": "https://example.test/v1",
        "default_model": "sample-model",
        "api_key_env": None,
        "tool_mode": "auto",
        "enabled": True,
        "options": {"temperature": 0.4, "max_tokens": 1024, "context_length": 8192},
    }
    base.update(changes)
    return base


class ProviderProfileTests(unittest.TestCase):
    def test_default_registry_exposes_ollama_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = ProviderRegistry(Path(directory) / "providers.json")
            result = registry.list()
        self.assertEqual(result["default_provider"], "ollama-local")
        self.assertEqual(result["providers"][0]["type"], "ollama")

    def test_openai_compatible_https_profile_is_valid(self):
        result = validate_profile(profile())
        self.assertEqual(result["type"], "openai_compatible")

    def test_remote_http_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_profile(profile(base_url="http://example.test/v1"))

    def test_url_credentials_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_profile(profile(base_url="https://user:secret@example.test/v1"))

    def test_provider_secrets_are_environment_references_not_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "providers.json"
            registry = ProviderRegistry(path)
            with patch.dict(os.environ, {"UNIT_TEST_PROVIDER_KEY": "super-secret-test-value"}):
                saved = registry.upsert(profile(api_key_env="UNIT_TEST_PROVIDER_KEY"))
                listing = registry.list()
            raw = path.read_text(encoding="utf-8")
        self.assertEqual(saved["api_key_env"], "UNIT_TEST_PROVIDER_KEY")
        self.assertTrue(next(x for x in listing["providers"] if x["id"] == "compatible-test")["api_key_configured"])
        self.assertNotIn("super-secret-test-value", raw)

    def test_registry_can_switch_default_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = ProviderRegistry(Path(directory) / "providers.json")
            registry.upsert(profile())
            registry.set_default("compatible-test")
            self.assertEqual(registry.list()["default_provider"], "compatible-test")

    def test_cannot_delete_default_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = ProviderRegistry(Path(directory) / "providers.json")
            with self.assertRaises(ValueError):
                registry.delete("ollama-local")


class FakeStreamResponse:
    def __init__(self, lines):
        self.lines = [line if isinstance(line, bytes) else line.encode("utf-8") for line in lines]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def __iter__(self):
        return iter(self.lines)


class ProviderStreamingTests(unittest.TestCase):
    def ollama_client(self):
        return ProviderClient(validate_profile(profile(
            id="ollama-test", type="ollama",
            base_url="http://127.0.0.1:11434", default_model="sample-model",
        )))

    def test_ollama_chat_normalizes_developer_role(self):
        client = self.ollama_client()
        response = {"message": {"role": "assistant", "content": "OK"}}
        messages = [
            {"role": "system", "content": "System policy."},
            {"role": "developer", "content": "Developer constraints."},
            {"role": "user", "content": "Hello."},
        ]
        with patch.object(client, "_request", return_value=response) as request:
            client.chat("sample-model", messages, tools=None)
        payload = request.call_args.args[2]
        self.assertEqual([item["role"] for item in payload["messages"]], ["system", "user"])
        self.assertIn("[System instructions]\nSystem policy.", payload["messages"][0]["content"])
        self.assertIn("[Developer instructions]\nDeveloper constraints.", payload["messages"][0]["content"])
        self.assertEqual(payload["messages"][1]["content"], "Hello.")

    def test_ollama_stream_normalizes_developer_role(self):
        client = self.ollama_client()
        response = FakeStreamResponse(['{"message":{"content":"OK"},"done":true}'])
        messages = [
            {"role": "developer", "content": "Use concise answers."},
            {"role": "user", "content": "Hello."},
        ]
        with patch("persistent.providers.urllib.request.urlopen", return_value=response) as opened:
            result = client.stream_chat("sample-model", messages)
        payload = json.loads(opened.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(result["content"], "OK")
        self.assertEqual([item["role"] for item in payload["messages"]], ["system", "user"])
        self.assertIn("[Developer instructions]\nUse concise answers.", payload["messages"][0]["content"])

    def test_openai_compatible_sse_streams_deltas_in_order(self):
        client = ProviderClient(validate_profile(profile()))
        response = FakeStreamResponse([
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            'data: {"choices":[{"delta":{"content":" world"}}]}',
            "data: [DONE]",
        ])
        chunks = []
        with patch("persistent.providers.urllib.request.urlopen", return_value=response) as opened:
            result = client.stream_chat("sample-model", [{"role": "user", "content": "Hi"}], on_delta=chunks.append)
        self.assertEqual(chunks, ["Hello", " world"])
        self.assertEqual(result["content"], "Hello world")
        payload = json.loads(opened.call_args.args[0].data.decode("utf-8"))
        self.assertTrue(payload["stream"])

    def test_ollama_ndjson_streams_deltas_in_order(self):
        client = ProviderClient(validate_profile(profile(
            id="ollama-test", type="ollama", base_url="http://127.0.0.1:11434",
            default_model="sample-model",
        )))
        response = FakeStreamResponse([
            '{"message":{"content":"Part one"}}',
            '{"message":{"content":" part two"},"done":true}',
        ])
        chunks = []
        with patch("persistent.providers.urllib.request.urlopen", return_value=response):
            result = client.stream_chat("sample-model", [{"role": "user", "content": "Hi"}], on_delta=chunks.append)
        self.assertEqual(chunks, ["Part one", " part two"])
        self.assertEqual(result["content"], "Part one part two")

    def test_streaming_json_mode_falls_back_only_before_first_delta(self):
        client = ProviderClient(validate_profile(profile()))
        requests = []
        response = FakeStreamResponse(['data: {"choices":[{"delta":{"content":"{}"}}]}', "data: [DONE]"])

        def open_request(request, timeout):
            requests.append(json.loads(request.data.decode("utf-8")))
            if len(requests) == 1:
                raise urllib.error.HTTPError(request.full_url, 400, "Unsupported response_format", {}, io.BytesIO(b"unsupported"))
            return response

        with patch("persistent.providers.urllib.request.urlopen", side_effect=open_request):
            result = client.stream_chat(
                "sample-model", [{"role": "user", "content": "JSON"}],
                json_mode=True,
            )
        self.assertEqual(result["content"], "{}")
        self.assertIn("response_format", requests[0])
        self.assertNotIn("response_format", requests[1])

    def test_provider_stream_rejects_malformed_sse_without_synthesizing_text(self):
        client = ProviderClient(validate_profile(profile()))
        response = FakeStreamResponse(["data: {not-json}"])
        with patch("persistent.providers.urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(ProviderError, "malformed SSE JSON"):
                client.stream_chat("sample-model", [{"role": "user", "content": "Hi"}])

    def test_openai_stream_without_finish_or_done_marker_is_rejected(self):
        client = ProviderClient(validate_profile(profile()))
        response = FakeStreamResponse(['data: {"choices":[{"delta":{"content":"truncated"}}]}'])
        deltas = []
        with patch("persistent.providers.urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(ProviderError, "without a terminal"):
                client.stream_chat(
                    "sample-model", [{"role": "user", "content": "Hi"}],
                    on_delta=deltas.append,
                )
        self.assertEqual(deltas, ["truncated"])

    def test_ollama_stream_without_done_marker_is_rejected(self):
        client = ProviderClient(validate_profile(profile(
            id="ollama-test", type="ollama", base_url="http://127.0.0.1:11434",
            default_model="sample-model",
        )))
        response = FakeStreamResponse(['{"message":{"content":"truncated"}}'])
        with patch("persistent.providers.urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(ProviderError, "without a terminal"):
                client.stream_chat("sample-model", [{"role": "user", "content": "Hi"}])

    def test_callback_cancellation_propagates_without_returning_partial_as_success(self):
        client = ProviderClient(validate_profile(profile()))
        response = FakeStreamResponse(['data: {"choices":[{"delta":{"content":"partial"}}]}', "data: [DONE]"])
        def cancel(_delta):
            raise RuntimeError("cancelled")
        with patch("persistent.providers.urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                client.stream_chat("sample-model", [{"role": "user", "content": "Hi"}], on_delta=cancel)


class ToolProtocolTests(unittest.TestCase):
    def test_prompted_action_parses_registered_action_envelope(self):
        action = parse_prompted_action(
            'Please run this: <persistent_action>{"name":"get_local_time","arguments":{}}</persistent_action>'
        )
        self.assertEqual(action["name"], "get_local_time")
        self.assertEqual(action["arguments"], {})

    def test_prompted_action_rejects_malformed_or_non_object_payload(self):
        self.assertIsNone(parse_prompted_action("<persistent_action>not json</persistent_action>"))
        self.assertIsNone(parse_prompted_action('<persistent_action>["not","an","object"]</persistent_action>'))

    def test_openai_compatible_tool_calls_are_normalized(self):
        client = ProviderClient(validate_profile(profile()))
        response = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_123",
                        "type": "function",
                        "function": {"name": "get_local_time", "arguments": "{}"},
                    }],
                }
            }]
        }
        with patch.object(client, "_request", return_value=response):
            result = client.chat("sample-model", [{"role": "user", "content": "time?"}], [
                {"type": "function", "function": {"name": "get_local_time", "parameters": {"type": "object"}}}
            ])
        self.assertEqual(result["tool_calls"][0]["name"], "get_local_time")
        self.assertEqual(result["tool_calls"][0]["arguments"], {})
        self.assertEqual(client.tool_result_message(result["tool_calls"][0], "get_local_time", {"ok": True})["tool_call_id"], "call_123")

    def test_json_mode_requests_openai_json_object(self):
        client = ProviderClient(validate_profile(profile()))
        response = {"choices": [{"message": {"role": "assistant", "content": '{"ok":true}'}}]}
        with patch.object(client, "_request", return_value=response) as request:
            result = client.chat(
                "sample-model", [{"role": "user", "content": "Return JSON."}],
                tools=None, json_mode=True,
            )
        self.assertEqual(result["content"], '{"ok":true}')
        self.assertEqual(request.call_args.args[2]["response_format"], {"type": "json_object"})
        self.assertLessEqual(request.call_args.args[2]["temperature"], 0.2)

    def test_json_mode_falls_back_when_openai_endpoint_rejects_response_format(self):
        client = ProviderClient(validate_profile(profile()))
        response = {"choices": [{"message": {"role": "assistant", "content": '{"ok":true}'}}]}
        with patch.object(
            client, "_request",
            side_effect=[ProviderError("response_format unsupported", 400), response],
        ) as request:
            client.chat(
                "sample-model", [{"role": "user", "content": "Return JSON."}],
                tools=None, json_mode=True,
            )
        self.assertEqual(request.call_count, 2)
        self.assertNotIn("response_format", request.call_args.args[2])

    def test_auto_mode_falls_back_when_provider_rejects_native_tools(self):
        client = ProviderClient(validate_profile(profile()))
        plain_response = {"choices": [{"message": {"role": "assistant", "content": "I can help."}}]}
        with patch.object(
            client, "_request",
            side_effect=[ProviderError("tools not supported", 400), plain_response],
        ) as request:
            result = client.chat(
                "sample-model",
                [{"role": "system", "content": "You are Recursive."}, {"role": "user", "content": "Hi"}],
                [{"type": "function", "function": {"name": "get_local_time", "parameters": {"type": "object"}}}],
            )
        self.assertFalse(result["native_tools"])
        self.assertEqual(result["content"], "I can help.")
        self.assertEqual(request.call_count, 2)
        prompted_messages = request.call_args.args[2]["messages"]
        self.assertIn("<persistent_action>", prompted_messages[0]["content"])


if __name__ == "__main__":
    unittest.main()

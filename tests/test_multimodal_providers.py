"""Provider transport tests for Gemma 4 multimodal inputs."""
import base64
import tempfile
import unittest
from unittest.mock import patch

from persistent.providers import ProviderClient, ProviderError, validate_profile
from persistent.multimodal import MediaStore


def profile(provider_type="openai_compatible"):
    return validate_profile({
        "id": "multimodal-test",
        "name": "Multimodal test endpoint",
        "type": provider_type,
        "base_url": "https://example.test/v1" if provider_type == "openai_compatible" else "http://127.0.0.1:11434",
        "default_model": "gemma4:e2b",
        "api_key_env": None,
        "tool_mode": "prompted",
        "enabled": True,
        "options": {},
    })


class MultimodalProviderTests(unittest.TestCase):
    def test_openai_compatible_provider_passes_image_audio_and_video_frame_inputs(self):
        client = ProviderClient(profile())
        image_data = base64.b64encode(b"image").decode("ascii")
        audio_data = base64.b64encode(b"audio").decode("ascii")
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What happens in this clip?"},
                {"type": "text", "text": "[Video frame at 0.000 seconds]"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_data}},
                {"type": "input_audio", "input_audio": {"data": audio_data, "format": "wav"}},
            ],
        }]
        prepared = client._prepare_messages(messages)
        self.assertEqual(prepared, messages)

    def test_ollama_provider_converts_image_blocks_to_native_images_array(self):
        client = ProviderClient(profile("ollama"))
        image_data = base64.b64encode(b"image").decode("ascii")
        prepared = client._prepare_messages([{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_data}},
            ],
        }])
        self.assertEqual(prepared[0]["content"], "Describe this.")
        self.assertEqual(prepared[0]["images"], [image_data])

    def test_ollama_provider_preserves_audio_for_openai_compatible_route(self):
        client = ProviderClient(profile("ollama"))
        audio = {"type": "input_audio", "input_audio": {
            "data": base64.b64encode(b"audio").decode("ascii"), "format": "wav",
        }}
        prepared = client._prepare_messages([{
            "role": "user",
            "content": [{"type": "text", "text": "What do you hear?"}, audio],
        }])
        self.assertEqual(prepared[0]["content"][1], audio)

    def test_ollama_audio_chat_uses_v1_endpoint_and_forwards_audio(self):
        client = ProviderClient(profile("ollama"))
        audio = {"type": "input_audio", "input_audio": {
            "data": base64.b64encode(b"audio").decode("ascii"), "format": "wav",
        }}
        response = {"choices": [{"message": {"role": "assistant", "content": "I hear audio."}}]}
        with patch.object(client, "_request", return_value=response) as request:
            result = client.chat("gemma4:e2b", [{
                "role": "user",
                "content": [{"type": "text", "text": "Describe this."}, audio],
            }], tools=None)
        self.assertEqual(result["content"], "I hear audio.")
        self.assertTrue(request.call_args.args[1].endswith("/v1/chat/completions"))
        self.assertEqual(request.call_args.args[2]["messages"][0]["content"][1], audio)

    def test_ollama_durable_audio_reference_selects_audio_endpoint(self):
        client = ProviderClient(profile("ollama"))
        with tempfile.TemporaryDirectory() as temp:
            store = MediaStore(temp)
            client = ProviderClient(profile("ollama"), media_store=store)
            reference = store.save("audio", "audio/wav", b"persisted-audio", "wav")
            messages = [{"role": "user", "content": [reference]}]
            self.assertTrue(client._contains_audio(messages))
            hydrated = client._prepare_messages(messages)
            self.assertEqual(hydrated[0]["content"][0]["type"], "input_audio")
            self.assertEqual(
                base64.b64decode(hydrated[0]["content"][0]["input_audio"]["data"]),
                b"persisted-audio",
            )

    def test_ollama_audio_stream_uses_sse_endpoint(self):
        client = ProviderClient(profile("ollama"))
        class FakeResponse:
            def __init__(self):
                self.lines = [
                    b'data: {"choices":[{"delta":{"content":"audio "}}]}',
                    b'data: {"choices":[{"delta":{"content":"understood"},"finish_reason":"stop"}]}',
                    b'data: [DONE]',
                ]
            def __enter__(self):
                return self
            def __exit__(self, *_args):
                return False
            def __iter__(self):
                return iter(self.lines)
        audio = {"type": "input_audio", "input_audio": {
            "data": base64.b64encode(b"audio").decode("ascii"), "format": "wav",
        }}
        with patch("persistent.providers.urllib.request.urlopen", return_value=FakeResponse()) as opened:
            result = client.stream_chat("gemma4:e2b", [{
                "role": "user", "content": [audio],
            }])
        self.assertEqual(result["content"], "audio understood")
        self.assertIn("/v1/chat/completions", opened.call_args.args[0].full_url)

    def test_ollama_rejects_invalid_image_base64(self):
        client = ProviderClient(profile("ollama"))
        with self.assertRaisesRegex(ProviderError, "invalid base64"):
            client._prepare_messages([{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {
                    "url": "data:image/png;base64,@@@",
                }}],
            }])


if __name__ == "__main__":
    unittest.main()

"""Continuum multimodal API schema and adapter capability reporting tests."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from persistent import api


class ContinuumMultimodalApiTests(unittest.TestCase):
    def test_openai_chat_schema_accepts_image_audio_and_video_frame_content(self):
        body = api.OpenAIChatCompletionBody(messages=[
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}},
                {"type": "input_audio", "input_audio": {"data": "YXVkaW8=", "format": "wav"}},
                {"type": "video_frame", "timestamp": 0, "image_url": {"url": "data:image/jpeg;base64,anBn"}},
            ]},
        ])
        self.assertEqual(len(body.messages), 1)
        self.assertEqual([item["type"] for item in body.messages[0].content], [
            "image_url", "input_audio", "video_frame",
        ])

    def test_capability_report_includes_ollama_audio_route(self):
        settings = SimpleNamespace(provider_id="ollama-local", model="recursive-gemma4-e2b")
        client = SimpleNamespace(model="recursive-gemma4-e2b")
        with patch.object(api, "get_settings", return_value=settings), \
             patch.object(api.PROVIDERS, "get", return_value={"type": "ollama"}), \
             patch.object(api.PROVIDERS, "client", return_value=client):
            result = api.modalities()
        self.assertEqual(result["adapter_modalities"], ["text", "image", "video_frames"])
        self.assertFalse(result["audio_adapter_available"])
        self.assertTrue(result["gemma4_audio_variant_detected"])
        self.assertEqual(result["backend_capability_check"], "required")

    def test_capability_report_exposes_audio_forwarding_for_compatible_provider(self):
        settings = SimpleNamespace(provider_id="compatible", model="google/gemma-4-E2B-it")
        client = SimpleNamespace(model="google/gemma-4-E2B-it")
        with patch.object(api, "get_settings", return_value=settings), \
             patch.object(api.PROVIDERS, "get", return_value={"type": "openai_compatible"}), \
             patch.object(api.PROVIDERS, "client", return_value=client):
            result = api.modalities()
        self.assertIn("audio", result["adapter_modalities"])
        self.assertTrue(result["audio_adapter_available"])
        self.assertTrue(result["gemma4_audio_variant_detected"])
        self.assertIn("must implement", result["audio_note"])


if __name__ == "__main__":
    unittest.main()

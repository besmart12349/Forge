"""Multimodal message validation and durable attachment tests."""
import base64
import tempfile
import unittest
from pathlib import Path

from persistent.multimodal import (
    MediaStore,
    MultimodalInputError,
    content_text,
    decode_task_messages,
    encode_task_messages,
    materialize_messages,
    normalize_content,
    normalize_messages,
)


def data_url(mime="image/png", payload=b"tiny-image"):
    return "data:" + mime + ";base64," + base64.b64encode(payload).decode("ascii")


class MultimodalInputTests(unittest.TestCase):
    def test_image_attachment_is_persisted_as_reference_and_reloaded(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MediaStore(temp)
            original = data_url(payload=b"image-payload")
            messages = normalize_messages([{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": original}},
                    {"type": "text", "text": "Describe this image."},
                ],
            }], persist_media=True, store=store)
            reference = messages[0]["content"][0]
            self.assertEqual(reference["type"], "continuum_media_ref")
            self.assertEqual(reference["kind"], "image")
            hydrated = materialize_messages(messages, store)
            self.assertEqual(hydrated[0]["content"][0]["image_url"]["url"], original)
            self.assertEqual(content_text(hydrated[0]["content"]), "Describe this image.")

    def test_audio_attachment_is_durable_and_reloaded_as_input_audio(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MediaStore(temp)
            audio = base64.b64encode(b"RIFF-audio-fixture").decode("ascii")
            messages = normalize_messages([{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe this recording."},
                    {"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}},
                ],
            }], persist_media=True, store=store)
            reference = messages[0]["content"][1]
            self.assertEqual(reference["kind"], "audio")
            self.assertEqual(reference["format"], "wav")
            hydrated = materialize_messages(messages, store)
            self.assertEqual(hydrated[0]["content"][1]["type"], "input_audio")
            self.assertEqual(
                base64.b64decode(hydrated[0]["content"][1]["input_audio"]["data"]),
                b"RIFF-audio-fixture",
            )

    def test_timestamped_video_frames_become_interleaved_text_and_images(self):
        frames = [
            {"type": "video_frame", "timestamp": 0.0, "image_url": {"url": data_url(payload=b"frame-0")}},
            {"type": "video_frame", "timestamp": 1.0, "image_url": {"url": data_url(payload=b"frame-1")}},
            {"type": "text", "text": "Summarize the clip."},
        ]
        normalized = normalize_content(frames)
        self.assertEqual([x["type"] for x in normalized], ["text", "image_url", "text", "image_url", "text"])
        self.assertIn("0.000 seconds", normalized[0]["text"])
        self.assertIn("1.000 seconds", normalized[2]["text"])
        self.assertEqual(normalized[-1]["text"], "Summarize the clip.")

    def test_video_frames_are_persisted_for_perseverance(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MediaStore(temp)
            messages = normalize_messages([{
                "role": "user",
                "content": [{"type": "video_frame", "timestamp": "00:00:02.000",
                             "image_url": {"url": data_url(payload=b"frame")}}],
            }], persist_media=True, store=store)
            self.assertEqual(messages[0]["content"][0]["type"], "text")
            self.assertEqual(messages[0]["content"][1]["kind"], "image")
            hydrated = materialize_messages(messages, store)
            self.assertEqual(hydrated[0]["content"][1]["type"], "image_url")

    def test_remote_images_are_rejected_for_durable_tasks(self):
        with self.assertRaisesRegex(MultimodalInputError, "Durable tasks require"):
            normalize_content(
                [{"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}],
                persist_media=True,
            )

    def test_bad_mime_base64_and_audio_formats_are_rejected(self):
        with self.assertRaises(MultimodalInputError):
            normalize_content([{"type": "image_url", "image_url": {"url": data_url("image/svg+xml")}}])
        with self.assertRaises(MultimodalInputError):
            normalize_content([{"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@"}}])
        with self.assertRaises(MultimodalInputError):
            normalize_content([{"type": "input_audio", "input_audio": {"data": "YWJj", "format": "aac"}}])

    def test_video_frame_count_duration_and_order_are_bounded(self):
        with self.assertRaisesRegex(MultimodalInputError, "strictly increasing"):
            normalize_content([
                {"type": "video_frame", "timestamp": 2, "image_url": {"url": data_url()}},
                {"type": "video_frame", "timestamp": 1, "image_url": {"url": data_url()}},
            ])
        with self.assertRaisesRegex(MultimodalInputError, "60 seconds"):
            normalize_content([{
                "type": "video_frame", "timestamp": 61, "image_url": {"url": data_url()},
            }])
        frames = [
            {"type": "video_frame", "timestamp": i, "image_url": {"url": data_url()}}
            for i in range(61)
        ]
        with self.assertRaisesRegex(MultimodalInputError, "60 frames"):
            normalize_content(frames)

    def test_task_message_bundle_keeps_references_not_binary_blobs(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MediaStore(temp)
            original = data_url(payload=b"persisted-video-frame")
            messages = normalize_messages([{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What changes?"},
                    {"type": "image_url", "image_url": {"url": original}},
                ],
            }], persist_media=True, store=store)
            prompt = encode_task_messages(messages)
            self.assertTrue(prompt.startswith("CONTINUUM_MULTIMODAL_TASK_V1\n"))
            self.assertNotIn("persisted-video-frame", prompt)
            decoded = decode_task_messages(prompt)
            self.assertEqual(decoded, messages)
            hydrated = materialize_messages(decoded, store)
            self.assertEqual(hydrated[0]["content"][1]["image_url"]["url"], original)

    def test_media_store_rejects_unknown_kinds_and_mismatched_audio_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MediaStore(temp)
            with self.assertRaisesRegex(MultimodalInputError, "kind must be image or audio"):
                store.save("video", "video/mp4", b"video")
            with self.assertRaisesRegex(MultimodalInputError, "same encoding"):
                store.save("audio", "audio/mpeg", b"audio", "wav")
            with self.assertRaisesRegex(MultimodalInputError, "same encoding"):
                store.save("audio", "audio/wav", b"audio", "mp3")

    def test_media_store_rejects_non_string_reference_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MediaStore(temp)
            with self.assertRaisesRegex(MultimodalInputError, "Invalid Continuum media type"):
                store.read({"media_id": "a" * 32, "kind": [], "mime_type": "image/png"})
            with self.assertRaisesRegex(MultimodalInputError, "Invalid Continuum media MIME type"):
                store.read({"media_id": "a" * 32, "kind": "image", "mime_type": []})

    def test_media_store_rejects_corrupted_audio_reference_format(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MediaStore(temp)
            reference = store.save("audio", "audio/wav", b"audio-payload", "wav")
            reference["format"] = "mp3"
            with self.assertRaisesRegex(MultimodalInputError, "Invalid Continuum audio format"):
                materialize_messages([{"role": "user", "content": [reference]}], store)

    def test_media_store_rejects_image_reference_with_audio_format(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MediaStore(temp)
            reference = store.save("image", "image/png", b"image-payload")
            reference["format"] = "wav"
            with self.assertRaisesRegex(MultimodalInputError, "cannot declare an audio format"):
                materialize_messages([{"role": "user", "content": [reference]}], store)

    def test_text_only_input_remains_backward_compatible(self):
        self.assertEqual(normalize_content("Hello."), "Hello.")
        self.assertEqual(content_text("Hello."), "Hello.")


    def test_store_allows_bounded_multimodal_task_prompt_without_relaxing_text_limit(self):
        from persistent.store import PersistentStore

        with tempfile.TemporaryDirectory() as temp:
            store = PersistentStore(Path(temp))
            task_prompt = encode_task_messages([{
                "role": "user",
                "content": [{"type": "text", "text": "x" * 13000}],
            }])
            task = store.create_task("Multimodal task", task_prompt, "balanced")
            self.assertTrue(task["prompt"].startswith("CONTINUUM_MULTIMODAL_TASK_V1\n"))
            with self.assertRaisesRegex(ValueError, "12000 characters"):
                store.create_task("Regular task", "x" * 12001, "balanced")



if __name__ == "__main__":
    unittest.main()

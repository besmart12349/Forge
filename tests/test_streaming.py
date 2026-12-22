from __future__ import annotations

import json
import unittest

from persistent.streaming import IncrementalControlFieldStreamer


class IncrementalControlFieldStreamerTests(unittest.TestCase):
    def decode_chunks(self, text: str, chunks: list[str]) -> tuple[str, IncrementalControlFieldStreamer]:
        parser = IncrementalControlFieldStreamer()
        visible = "".join(parser.feed(chunk) for chunk in chunks)
        return visible, parser

    def test_done_result_streams_across_arbitrary_chunk_boundaries(self):
        expected = 'First line.\nQuoted: "hello".\nUnicode: 🚀 and café.'
        envelope = {
            "continuum": "1",
            "action": "done",
            "payload": {"result": expected},
        }
        raw = json.dumps(envelope, ensure_ascii=True, separators=(",", ":"))
        chunks = [raw[index:index + 1] for index in range(len(raw))]
        visible, parser = self.decode_chunks(raw, chunks)
        self.assertEqual(visible, expected)
        self.assertTrue(parser.closed)
        self.assertFalse(parser.invalid)
        self.assertEqual(parser.action, "done")
        self.assertEqual(parser.field, "result")

    def test_continue_message_streams_but_checkpoint_is_not_exposed(self):
        envelope = {
            "continuum": "1",
            "action": "continue",
            "payload": {
                "message": "Reviewed the first source.",
                "checkpoint": {"completed": ["source one"], "next_actions": ["verify"]},
            },
        }
        raw = json.dumps(envelope, separators=(",", ":"))
        parser = IncrementalControlFieldStreamer()
        visible = "".join(parser.feed(raw[i:i + 7]) for i in range(0, len(raw), 7))
        self.assertEqual(visible, envelope["payload"]["message"])
        self.assertTrue(parser.closed)

    def test_different_payload_field_order_falls_back_without_partial_stream(self):
        raw = json.dumps({
            "continuum": "1",
            "action": "done",
            "payload": {"checkpoint": {"phase": 1}, "result": "Do not stream this yet."},
        })
        parser = IncrementalControlFieldStreamer()
        visible = parser.feed(raw)
        self.assertEqual(visible, "")
        self.assertTrue(parser.invalid)

    def test_invalid_escape_is_rejected(self):
        parser = IncrementalControlFieldStreamer()
        raw = '{"continuum":"1","action":"done","payload":{"result":"bad\\q"}}'
        parser.feed(raw)
        self.assertTrue(parser.invalid)

    def test_stream_buffer_limit_fails_closed(self):
        parser = IncrementalControlFieldStreamer(max_chars=64)
        self.assertEqual(parser.feed('{"continuum":"1","action":"done","payload":{"result":"x'), "")
        parser.feed("y" * 100)
        self.assertTrue(parser.invalid)
        self.assertEqual(parser.feed("more"), "")

    def test_noncanonical_top_level_order_never_streams_provisional_text(self):
        parser = IncrementalControlFieldStreamer()
        raw = '{"action":"done","continuum":"1","payload":{"result":"Do not stream."}}'
        self.assertEqual(parser.feed(raw), "")
        self.assertFalse(parser.started)

    def test_plain_chat_is_not_extracted_as_a_control_field(self):
        parser = IncrementalControlFieldStreamer()
        self.assertEqual(parser.feed("This is ordinary text, not a control envelope."), "")
        self.assertFalse(parser.started)


if __name__ == "__main__":
    unittest.main()

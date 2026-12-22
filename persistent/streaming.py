"""Incremental extraction of safe visible text from streamed Continuum JSON.

Only the first, explicitly ordered user-visible payload field is exposed. The
whole envelope is still parsed and validated before the runtime commits it.
"""
from __future__ import annotations

import re


class IncrementalControlFieldStreamer:
    FIELD_BY_ACTION = {
        "continue": "message",
        "checkpoint": "message",
        "done": "result",
        "dream": "result",
        "pause": "reason",
    }
    ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}

    def __init__(self, max_chars: int = 24000):
        self.max_chars = max_chars
        self.buffer = ""
        self.action = None
        self.field = None
        self.position = 0
        self.started = False
        self.closed = False
        self.escaped = False
        self.unicode_remaining = 0
        self.unicode_digits = ""
        self.pending_high_surrogate = None
        self.pending_output = ""
        self.invalid = False

    def feed(self, chunk: str) -> str:
        if not isinstance(chunk, str) or self.closed or self.invalid:
            return ""
        self.buffer += chunk
        if len(self.buffer) > self.max_chars:
            self.invalid = True
            self.pending_output = ""
            return ""
        if not self.started:
            prefix_match = re.match(
                r'\s*\{\s*"continuum"\s*:\s*"1"\s*,\s*"action"\s*:\s*"(continue|checkpoint|done|dream|pause)"\s*,\s*"payload"\s*:\s*\{',
                self.buffer,
            )
            if not prefix_match:
                return ""
            self.action = prefix_match.group(1)
            self.field = self.FIELD_BY_ACTION[self.action]
            rest_start = prefix_match.end()
            remainder = self.buffer[rest_start:]
            header = '"' + self.field + '"'
            partial = remainder.lstrip()
            if len(partial) < len(header) and header.startswith(partial):
                return ""
            if not partial.startswith(header):
                self.invalid = True
                return ""
            tail = partial[len(header):].lstrip()
            if not tail:
                return ""
            if tail[0] != ":":
                self.invalid = True
                return ""
            tail = tail[1:].lstrip()
            if not tail:
                return ""
            if tail[0] != '"':
                self.invalid = True
                return ""
            field_match = re.match(r'\s*"' + re.escape(self.field) + r'"\s*:\s*"', remainder)
            if not field_match:
                return ""
            self.position = rest_start + field_match.end()
            self.started = True
        output = []
        while self.position < len(self.buffer) and not self.closed:
            char = self.buffer[self.position]
            if self.unicode_remaining:
                if char not in "0123456789abcdefABCDEF":
                    self.invalid = True
                    self.pending_output = ""
                    return ""
                self.unicode_digits += char
                self.unicode_remaining -= 1
                self.position += 1
                if self.unicode_remaining == 0:
                    self._append_codepoint(int(self.unicode_digits, 16), output)
                    self.unicode_digits = ""
                continue
            if self.escaped:
                self.escaped = False
                self.position += 1
                if char == "u":
                    self.unicode_remaining = 4
                    self.unicode_digits = ""
                    continue
                if char not in self.ESCAPES:
                    self.invalid = True
                    self.pending_output = ""
                    return ""
                self._flush_surrogate(output)
                output.append(self.ESCAPES[char])
                continue
            if char == "\\":
                self.escaped = True
                self.position += 1
                continue
            if char == '"':
                self._flush_surrogate(output)
                self.closed = True
                self.position += 1
                break
            self._flush_surrogate(output)
            output.append(char)
            self.position += 1
        self.pending_output += "".join(output)
        # Buffer short fragments until a newline, a useful chunk size, or the
        # visible field closes. A later malformed envelope can then be reset
        # without leaking a one-character partial result.
        if self.closed:
            ready = self.pending_output
            self.pending_output = ""
            return ready
        if len(self.pending_output) >= 64 or "\n" in self.pending_output:
            ready = self.pending_output
            self.pending_output = ""
            return ready
        return ""

    def _append_codepoint(self, code: int, output: list[str]) -> None:
        if 0xD800 <= code <= 0xDBFF:
            self._flush_surrogate(output)
            self.pending_high_surrogate = code
        elif 0xDC00 <= code <= 0xDFFF:
            if self.pending_high_surrogate is None:
                output.append("\uFFFD")
            else:
                combined = 0x10000 + ((self.pending_high_surrogate - 0xD800) << 10) + (code - 0xDC00)
                output.append(chr(combined))
                self.pending_high_surrogate = None
        else:
            self._flush_surrogate(output)
            output.append(chr(code))

    def _flush_surrogate(self, output: list[str]) -> None:
        if self.pending_high_surrogate is not None:
            output.append("\uFFFD")
            self.pending_high_surrogate = None

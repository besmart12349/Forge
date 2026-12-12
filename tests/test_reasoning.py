"""Reasoning preservation and effort-control regression tests."""
from __future__ import annotations

import unittest

from reasoning import (
    apply_reasoning_emphasis,
    format_chat_prompt,
    normalize_structured_reasoning_rows,
    reasoning_stats,
    row_has_reasoning,
    validate_reasoning_emphasis,
)


class FakeTokenizer:
    def __init__(self, chat_template: str, reject_kwargs: bool = False):
        self.chat_template = chat_template
        self.reject_kwargs = reject_kwargs
        self.kwargs = None

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        if self.reject_kwargs and kwargs:
            raise TypeError("template kwargs are not supported")
        self.kwargs = kwargs
        return "formatted prompt"


class FakeMLXTokenizer:
    def __init__(self):
        self._thinking_kwarg = "enable_thinking"
        self.kwargs = None

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        self.kwargs = kwargs
        return "mlx formatted prompt"


class ReasoningDatasetTests(unittest.TestCase):
    def test_detects_inline_and_structured_reasoning(self):
        rows = [
            {"messages": [
                {"role": "user", "content": "Solve this."},
                {"role": "assistant", "content": "<think>Check the constraints.</think>Answer."},
            ]},
            {"messages": [
                {"role": "assistant", "content": "", "reasoning_content": "Compare both cases."},
                {"role": "assistant", "content": "The second case works."},
            ]},
            {"messages": [
                {"role": "assistant", "channel": "analysis", "content": "Factor the expression."},
                {"role": "assistant", "channel": "final", "content": "The answer is 12."},
            ]},
            {"prompt": "Solve this.", "completion": "<think>unfinished"},
            {"messages": [{"role": "assistant", "content": "Ordinary answer."}]},
        ]
        self.assertTrue(all(row_has_reasoning(row) for row in rows[:3]))
        self.assertFalse(row_has_reasoning(rows[3]))  # An unclosed, analysis-only trace is not a complete training example.
        self.assertFalse(row_has_reasoning(rows[4]))
        stats = reasoning_stats(rows)
        self.assertEqual(stats["think_rows"], 2)
        self.assertEqual(stats["think_blocks"], 1)
        self.assertEqual(stats["unclosed_think"], 1)
        self.assertEqual(stats["reasoning_rows"], 4)
        self.assertEqual(stats["reasoning_answer_rows"], 3)
        self.assertIsNotNone(validate_reasoning_emphasis(rows, "high"))

    def test_think_tags_match_their_own_closing_tag_and_allow_plain_rows(self):
        rows = [
            {"messages": [{"role": "assistant", "content": "<think>Reasoning.</think>Final answer."}]},
            {"messages": [{"role": "assistant", "content": "<THINKING>Reasoning.</THINKING>Final answer."}]},
            {"messages": [{"role": "assistant", "content": "Ordinary answer without a think block."}]},
            {"messages": [{"role": "assistant", "content": "<think>Reasoning.</thinking>Final answer."}]},
        ]
        stats = reasoning_stats(rows)
        self.assertEqual(stats["think_rows"], 3)
        self.assertEqual(stats["think_blocks"], 2)
        self.assertEqual(stats["unclosed_think"], 1)
        self.assertEqual(stats["reasoning_answer_rows"], 2)

    def test_structured_reasoning_without_inline_tags_is_valid(self):
        rows = [
            {"messages": [
                {"role": "assistant", "reasoning_content": "Work through the evidence.", "content": ""},
                {"role": "assistant", "content": "Conclusion."},
            ]}
        ]
        self.assertIsNone(validate_reasoning_emphasis(rows, "medium"))
        self.assertIsNotNone(validate_reasoning_emphasis([{"text": "No reasoning"}], "ultra"))

    def test_raw_text_reasoning_needs_a_final_answer(self):
        complete = {"text": "<think>Compare both cases.</think>The second case is valid."}
        analysis_only = {"text": "<think>Compare both cases."}
        self.assertTrue(row_has_reasoning(complete))
        self.assertFalse(row_has_reasoning(analysis_only))
        stats = reasoning_stats([complete, analysis_only])
        self.assertEqual(stats["reasoning_rows"], 2)
        self.assertEqual(stats["reasoning_answer_rows"], 1)

    def test_preserve_profile_does_not_change_dataset(self):
        rows = [
            {"messages": [{"role": "assistant", "content": "<think>One.</think>Final."}]},
            {"messages": [{"role": "assistant", "content": "Plain answer."}]},
        ]
        result, stats = apply_reasoning_emphasis(rows, "preserve", seed=42)
        self.assertEqual(result, rows)
        self.assertEqual(stats["reasoning_added_rows"], 0)
        self.assertEqual(stats["reasoning_train_examples"], 2)

    def test_high_emphasis_is_bounded_and_deterministic(self):
        rows = [
            {"messages": [{"role": "assistant", "content": "<think>Reason 1.</think>Answer 1."}]},
            {"messages": [{"role": "assistant", "reasoning_content": "Reason 2.", "content": "Answer 2."}]},
        ] + [{"messages": [{"role": "assistant", "content": "Plain answer."}]} for _ in range(8)]
        first, stats = apply_reasoning_emphasis(rows, "high", seed=7)
        second, _ = apply_reasoning_emphasis(rows, "high", seed=7)
        self.assertEqual(first, second)
        self.assertEqual(stats["reasoning_source_rows"], 2)
        self.assertEqual(stats["reasoning_added_rows"], 6)
        self.assertEqual(stats["reasoning_train_examples"], 16)
        self.assertEqual(stats["reasoning_train_percent"], 50.0)
        # Original rows are still present exactly as supplied.
        for row in rows:
            self.assertIn(row, first)

    def test_vision_pairs_keep_their_source_path_when_rebalanced(self):
        rows = [
            ({"messages": [{"role": "assistant", "reasoning_content": "Inspect image.", "content": "A chart."}]}, "dataset-a"),
            ({"messages": [{"role": "assistant", "content": "A plain description."}]}, "dataset-b"),
            ({"messages": [{"role": "assistant", "content": "Another description."}]}, "dataset-c"),
            ({"messages": [{"role": "assistant", "content": "One more description."}]}, "dataset-d"),
        ]
        result, stats = apply_reasoning_emphasis(rows, "medium", seed=1)
        self.assertGreater(stats["reasoning_added_rows"], 0)
        self.assertTrue(all(isinstance(item, tuple) and item[1] in {"dataset-a", "dataset-b", "dataset-c", "dataset-d"} for item in result))
        self.assertTrue(all(item[0] in [row[0] for row in rows] for item in result))

    def test_structured_prompt_completion_and_qa_are_converted_to_chat(self):
        rows = [
            {"prompt": "Solve this.", "reasoning_content": "Compare the two cases.", "completion": "The second case wins."},
            {"user": "Explain the graph.", "analysis": "Read the axes first.", "assistant": "It is increasing."},
            {"prompt": "Plain prompt.", "completion": "Plain completion."},
        ]
        converted, count = normalize_structured_reasoning_rows(rows)
        self.assertEqual(count, 2)
        self.assertEqual(converted[0]["messages"][0], {"role": "user", "content": "Solve this."})
        self.assertEqual(converted[0]["messages"][1]["reasoning_content"], "Compare the two cases.")
        self.assertEqual(converted[0]["messages"][1]["content"], "The second case wins.")
        self.assertEqual(converted[1]["messages"][1]["reasoning_content"], "Read the axes first.")
        self.assertEqual(converted[1]["messages"][1]["content"], "It is increasing.")
        self.assertEqual(converted[2], rows[2])
        # The uploaded source rows remain unchanged.
        self.assertNotIn("messages", rows[0])
        self.assertNotIn("messages", rows[1])

    def test_structured_conversion_preserves_vision_source_pairs(self):
        item = ({"prompt": "What is shown?", "reasoning_content": "Inspect the legend.", "completion": "A bar chart."}, "vision-data")
        converted, count = normalize_structured_reasoning_rows([item])
        self.assertEqual(count, 1)
        self.assertEqual(converted[0][1], "vision-data")
        self.assertEqual(converted[0][0]["messages"][1]["reasoning_content"], "Inspect the legend.")

    def test_message_rows_keep_and_attach_row_level_reasoning(self):
        row = {"messages": [
            {"role": "user", "content": "Solve this."},
            {"role": "assistant", "content": "Answer."},
        ], "reasoning_content": "Check the inputs first."}
        converted, count = normalize_structured_reasoning_rows([row])
        self.assertEqual(count, 1)
        self.assertEqual(converted[0]["messages"][-1]["reasoning_content"], "Check the inputs first.")
        self.assertNotIn("reasoning_content", converted[0])
        self.assertEqual(row["reasoning_content"], "Check the inputs first.")


class ReasoningEffortTests(unittest.TestCase):
    def test_template_reasoning_effort_maps_ultra_to_high(self):
        tokenizer = FakeTokenizer("{{ reasoning_effort }}")
        prompt, state = format_chat_prompt(tokenizer, [{"role": "user", "content": "Think."}], "ultra")
        self.assertEqual(prompt, "formatted prompt")
        self.assertEqual(tokenizer.kwargs, {"reasoning_effort": "high"})
        self.assertEqual(state["applied"], "high")
        self.assertTrue(state["supported"])

    def test_enable_thinking_template_only_has_binary_levels(self):
        tokenizer = FakeTokenizer("{{ enable_thinking }}")
        _, low = format_chat_prompt(tokenizer, [], "low")
        self.assertEqual(tokenizer.kwargs, {"enable_thinking": False})
        self.assertEqual(low["applied"], "off")
        _, high = format_chat_prompt(tokenizer, [], "high")
        self.assertEqual(tokenizer.kwargs, {"enable_thinking": True})
        self.assertIn("on/off only", high["note"])

    def test_mlx_wrapper_thinking_kwarg_is_supported(self):
        tokenizer = FakeMLXTokenizer()
        _, state = format_chat_prompt(tokenizer, [], "medium")
        self.assertEqual(tokenizer.kwargs, {"enable_thinking": True})
        self.assertEqual(state["control"], "enable_thinking")

    def test_unsupported_template_keeps_its_default(self):
        tokenizer = FakeTokenizer("{{ message.content }}")
        _, state = format_chat_prompt(tokenizer, [], "high")
        self.assertEqual(tokenizer.kwargs, {})
        self.assertFalse(state["supported"])
        self.assertIn("default behavior is unchanged", state["note"])

    def test_rejected_template_kwarg_falls_back_safely(self):
        tokenizer = FakeTokenizer("{{ reasoning_effort }}", reject_kwargs=True)
        _, state = format_chat_prompt(tokenizer, [], "high")
        self.assertEqual(tokenizer.kwargs, {})
        self.assertFalse(state["supported"])
        self.assertIn("rejected the effort setting", state["note"])

    def test_invalid_effort_is_rejected(self):
        with self.assertRaises(ValueError):
            format_chat_prompt(FakeTokenizer("{{ reasoning_effort }}"), [], "maximum")


if __name__ == "__main__":
    unittest.main()

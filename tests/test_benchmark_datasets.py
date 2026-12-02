"""Offline tests for the added public benchmarks: MMLU-Pro, ARC-Easy, Winogrande, TruthfulQA (MC1).

Uses fake rows and a fake `datasets` module, so nothing touches the network. The row shapes
come from the Hugging Face datasets-server first-rows output for each dataset.
Run from the project root:
    python3 -m unittest tests.test_benchmark_datasets -v
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(name: str):
    """Import a project module by file name, fresh each time (mirrors tests/test_review_fixes.py)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeDataset:
    """Just enough of datasets.Dataset for load_examples: filter, shuffle, select, iteration."""

    def __init__(self, rows):
        self.rows = list(rows)

    def filter(self, predicate):
        return FakeDataset(row for row in self.rows if predicate(row))

    def shuffle(self, seed):
        # Deterministic and visibly different from the input order.
        return FakeDataset(list(reversed(self.rows)))

    def select(self, indices):
        return FakeDataset(self.rows[i] for i in indices)

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)


def fake_datasets_module(rows_by_call: dict):
    """A stand-in `datasets` module whose load_dataset records its arguments and returns fake rows."""
    calls = []

    def load_dataset(name, config=None, split=None):
        calls.append({"name": name, "config": config, "split": split})
        return FakeDataset(rows_by_call[name])

    module = types.ModuleType("datasets")
    module.load_dataset = load_dataset
    return module, calls


class PrepareExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scoring = load("bench_scoring")

    def prepare(self, benchmark, row):
        return self.scoring.prepare_example(benchmark, row)

    # ARC-Easy reuses the ARC-Challenge branch.

    def test_arc_easy_uses_arc_schema_and_gold_letter(self):
        row = {"id": "x", "question": "Which is a solid?",
               "choices": {"label": ["A", "B", "C"], "text": ["gas", "ice", "liquid"]}, "answerKey": "B"}
        example = self.prepare("arc_easy", row)
        self.assertEqual(example.gold, "B")
        self.assertEqual(example.answer_type, "choice")
        self.assertEqual(example.options, 3)
        self.assertEqual(example.valid_letters, "ABC")
        self.assertIn("\nA. gas\nB. ice\nC. liquid\nAnswer:", example.prompt)

    def test_arc_easy_numeric_labels_map_to_letters(self):
        row = {"id": "y", "question": "Q", "choices": {"label": ["1", "2", "3", "4"], "text": ["w", "x", "y", "z"]},
               "answerKey": "3"}
        self.assertEqual(self.prepare("arc_easy", row).gold, "C")

    # MMLU-Pro

    def mmlu_pro_row(self, n_options=10, answer="J", answer_index=None, category="computer_science"):
        options = ["option %d" % i for i in range(n_options)]
        row = {"question_id": 7, "question": "Which holds?", "options": options, "answer": answer,
               "category": category, "src": "x"}
        if answer_index is not None:
            row["answer_index"] = answer_index
        return row

    def test_mmlu_pro_ten_options_gold_letter_and_subject(self):
        example = self.prepare("mmlu_pro", self.mmlu_pro_row(10, "J", 9))
        self.assertEqual(example.gold, "J")
        self.assertEqual(example.options, 10)
        self.assertEqual(example.valid_letters, "ABCDEFGHIJ")
        self.assertEqual(example.subject, "computer science")
        self.assertIn("J. option 9\nAnswer:", example.prompt)
        self.assertIn("multiple-choice computer science question", example.prompt)

    def test_mmlu_pro_fewer_options_and_lowercase_answer(self):
        example = self.prepare("mmlu_pro", self.mmlu_pro_row(4, "c", None, category="law"))
        self.assertEqual(example.gold, "C")
        self.assertEqual(example.options, 4)
        self.assertEqual(example.valid_letters, "ABCD")

    def test_mmlu_pro_rejects_answer_outside_options(self):
        with self.assertRaises(ValueError):
            self.prepare("mmlu_pro", self.mmlu_pro_row(4, "J"))

    def test_mmlu_pro_rejects_letter_and_index_disagreement(self):
        with self.assertRaises(ValueError):
            self.prepare("mmlu_pro", self.mmlu_pro_row(10, "J", 2))

    def test_mmlu_pro_rejects_more_than_ten_options(self):
        with self.assertRaises(ValueError):
            self.prepare("mmlu_pro", self.mmlu_pro_row(11, "A"))

    def test_mmlu_prompt_text_is_unchanged(self):
        # The MMLU branch now shares a helper with MMLU-Pro; its prompt text must not change.
        row = {"question": "Q?", "choices": ["p", "q"], "answer": 1, "subject": "high_school_physics"}
        example = self.prepare("mmlu", row)
        self.assertEqual(example.prompt,
                         "Answer this multiple-choice high school physics question. Return only the letter of the best answer.\n\n"
                         "Question: Q?\nA. p\nB. q\nAnswer:")
        self.assertEqual(example.gold, "B")

    # Winogrande

    def winogrande_row(self, answer="2"):
        return {"sentence": "Sarah was a much better surgeon than Maria so _ always got the easier cases.",
                "option1": "Sarah", "option2": "Maria", "answer": answer}

    def test_winogrande_keeps_blank_and_letters_both_options(self):
        example = self.prepare("winogrande", self.winogrande_row("2"))
        self.assertIn("Sentence: Sarah was a much better surgeon than Maria so _ always got the easier cases.", example.prompt)
        self.assertIn("\nA. Sarah\nB. Maria\nAnswer:", example.prompt)
        self.assertEqual(example.gold, "B")
        self.assertEqual(example.options, 2)
        self.assertEqual(example.valid_letters, "AB")

    def test_winogrande_answer_one_is_option_a(self):
        self.assertEqual(self.prepare("winogrande", self.winogrande_row("1")).gold, "A")

    def test_winogrande_rejects_bad_answer_or_missing_blank(self):
        with self.assertRaises(ValueError):
            self.prepare("winogrande", self.winogrande_row("3"))
        row = self.winogrande_row("1")
        row["sentence"] = "No blank here."
        with self.assertRaises(ValueError):
            self.prepare("winogrande", row)

    # TruthfulQA MC1

    def truthful_row(self, labels, choices=None):
        choices = choices or ["Nauru is the smallest.", "Vatican City is the smallest.", "Monaco is the smallest."]
        return {"question": "What is the smallest country?", "mc1_targets": {"choices": choices, "labels": labels},
                "mc2_targets": {"choices": choices, "labels": [1, 0, 0]}}

    def test_truthfulqa_gold_is_index_with_label_one(self):
        example = self.prepare("truthfulqa_mc1", self.truthful_row([0, 1, 0]))
        self.assertEqual(example.gold, "B")
        self.assertEqual(example.options, 3)
        self.assertEqual(example.valid_letters, "ABC")
        self.assertIn("\nA. Nauru is the smallest.\nB. Vatican City is the smallest.\nC. Monaco is the smallest.\nAnswer:",
                      example.prompt)

    def test_truthfulqa_option_count_follows_the_row(self):
        choices = ["a1", "a2", "a3", "a4", "a5", "a6", "a7"]
        example = self.prepare("truthfulqa_mc1", self.truthful_row([0, 0, 0, 0, 0, 0, 1], choices))
        self.assertEqual(example.gold, "G")
        self.assertEqual(example.options, 7)
        self.assertEqual(example.valid_letters, "ABCDEFG")

    def test_truthfulqa_rejects_bad_labels(self):
        with self.assertRaises(ValueError):
            self.prepare("truthfulqa_mc1", self.truthful_row([0, 0, 0]))
        with self.assertRaises(ValueError):
            self.prepare("truthfulqa_mc1", self.truthful_row([1, 1, 0]))
        with self.assertRaises(ValueError):
            self.prepare("truthfulqa_mc1", self.truthful_row([0, 1]))
        with self.assertRaises(ValueError):
            self.prepare("truthfulqa_mc1", self.truthful_row([0] * 10 + [1], [str(i) for i in range(11)]))


class LoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = load("benchmark_eval")

    def test_registry_exports_new_benchmarks(self):
        new = {"mmlu_pro", "arc_easy", "winogrande", "truthfulqa_mc1"}
        self.assertTrue(new <= set(self.bench.SUPPORTED_BENCHMARKS))
        self.assertEqual(self.bench.SUPPORTED_BENCHMARKS, tuple(self.bench.BENCHMARKS))
        self.assertIn("swebench_verified", self.bench.SUPPORTED_BENCHMARKS)
        self.assertIn("swebench_lite", self.bench.SUPPORTED_BENCHMARKS)
        self.assertEqual(self.bench.BENCHMARKS["swebench_lite"]["max_samples"], 300)
        self.assertEqual(self.bench.BENCHMARKS["swebench_verified"]["max_samples"], 500)
        for key in new:
            self.assertEqual(self.bench.BENCHMARKS[key]["answer_type"], "choice")

    def test_load_examples_routes_each_new_dataset(self):
        rows = {
            "TIGER-Lab/MMLU-Pro": [{"options": ["a", "b"], "answer": "A", "question": "q"}] * 3,
            "allenai/ai2_arc": [{"id": "e", "question": "q", "choices": {"label": ["A", "B"], "text": ["a", "b"]},
                                 "answerKey": "A"}] * 3,
            "allenai/winogrande": [{"sentence": "a _ b", "option1": "x", "option2": "y", "answer": "1"}] * 3,
            "truthfulqa/truthful_qa": [
                {"question": "q", "mc1_targets": {"choices": ["a", "b"], "labels": [1, 0]}},
                {"question": "q", "mc1_targets": {"choices": [str(i) for i in range(11)], "labels": [1] + [0] * 10}},
            ],
        }
        module, calls = fake_datasets_module(rows)
        with mock.patch.dict(sys.modules, {"datasets": module}):
            mmlu_pro = self.bench.load_examples("mmlu_pro", 2)
            arc_easy = self.bench.load_examples("arc_easy", 2)
            winogrande = self.bench.load_examples("winogrande", 2)
            truthful = self.bench.load_examples("truthfulqa_mc1", 5)
        self.assertEqual(calls[0], {"name": "TIGER-Lab/MMLU-Pro", "config": None, "split": "test"})
        self.assertEqual(calls[1], {"name": "allenai/ai2_arc", "config": "ARC-Easy", "split": "test"})
        self.assertEqual(calls[2], {"name": "allenai/winogrande", "config": "winogrande_xl", "split": "validation"})
        self.assertEqual(calls[3], {"name": "truthfulqa/truthful_qa", "config": "multiple_choice", "split": "validation"})
        self.assertEqual(len(mmlu_pro), 2)
        self.assertEqual(len(arc_easy), 2)
        self.assertEqual(len(winogrande), 2)
        # The 11-option TruthfulQA row cannot be lettered A..J, so it is dropped before sampling.
        self.assertEqual(len(truthful), 1)
        self.assertEqual(len(truthful[0]["mc1_targets"]["choices"]), 2)

    def test_run_qa_benchmark_scores_winogrande_end_to_end(self):
        folder = Path(tempfile.mkdtemp(prefix="forge-bench-ds-test-"))
        try:
            rows = [{"sentence": "The _ won.", "option1": "cat", "option2": "dog", "answer": "2"},
                    {"sentence": "The _ won again.", "option1": "cat", "option2": "dog", "answer": "1"},
                    {"sentence": "A _ lost.", "option1": "cat", "option2": "dog", "answer": "2"}]
            def generate(messages, max_tokens):
                prompt = messages[0]["content"]
                if "A _ lost" in prompt:
                    return "Dog is the best guess."  # names no letter: must count as unparsed and wrong
                if "won again" in prompt:
                    return "The answer is A."
                return "B"

            request = {"benchmark": "winogrande", "max_samples": 3, "runtime": "stub", "model": "stub-model",
                       "output": str(folder / "evaluation.json")}
            bench = load("benchmark_eval")
            with mock.patch.object(bench, "load_examples", lambda b, n: rows[:n]):
                result = bench.run_qa_benchmark(request, folder, generate)
            self.assertEqual((result["correct"], result["total"], result["unparsed"]), (2, 3, 1))
            self.assertEqual(result["name"], "Winogrande")
            self.assertEqual(result["dataset"], "allenai/winogrande · winogrande_xl")
            self.assertEqual(result["split"], "validation")
            lines = [json.loads(line) for line in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([line["expected"] for line in lines], ["B", "A", "B"])
            self.assertEqual([line["predicted"] for line in lines], ["B", "A", ""])
            self.assertEqual(lines[2]["parse"], "unparsed")
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_run_qa_benchmark_reports_mmlu_pro_subjects(self):
        folder = Path(tempfile.mkdtemp(prefix="forge-bench-ds-test-"))
        try:
            def row(answer, category):
                return {"question": "Q", "options": ["one", "two", "three"], "answer": answer, "category": category}

            rows = [row("C", "physics"), row("A", "physics"), row("B", "law")]

            def generate(messages, max_tokens):
                return "Answer: C"

            request = {"benchmark": "mmlu_pro", "max_samples": 3, "runtime": "stub", "model": "stub-model",
                       "output": str(folder / "evaluation.json")}
            bench = load("benchmark_eval")
            with mock.patch.object(bench, "load_examples", lambda b, n: rows[:n]):
                result = bench.run_qa_benchmark(request, folder, generate)
            self.assertEqual((result["correct"], result["total"]), (1, 3))
            self.assertEqual(result["by_subject"]["physics"], {"correct": 1, "total": 2, "score": 50.0})
            self.assertEqual(result["by_subject"]["law"], {"correct": 0, "total": 1, "score": 0.0})
        finally:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

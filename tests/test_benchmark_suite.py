"""Offline regression tests for Forge's expanded benchmark suite."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class ExpandedScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scoring = load("bench_scoring")
        cls.runner = load("benchmark_eval")

    def test_boolq_maps_yes_no_to_choice_labels(self):
        example = self.scoring.prepare_example("boolq", {
            "passage": "Water freezes at zero degrees Celsius.",
            "question": "Does water freeze at 0 C?",
            "answer": True,
        })
        self.assertEqual(example.gold, "A")
        self.assertTrue(self.runner.score_output(example, "A")["correct"])

    def test_choice_parser_accepts_boxed_answer(self):
        parsed = self.scoring.parse_choice(r"Reasoning omitted. Final: \boxed{C}")
        self.assertEqual(parsed.letter, "C")
        self.assertEqual(parsed.method, "explicit")

    def test_choice_parser_accepts_answer_tag(self):
        parsed = self.scoring.parse_choice("<answer>D</answer>")
        self.assertEqual(parsed.letter, "D")

    def test_choice_parser_accepts_final_option_with_explanation(self):
        parsed = self.scoring.parse_choice("A. This is the selected option.")
        self.assertEqual(parsed.letter, "A")
        self.assertEqual(parsed.method, "final_line")

    def test_text_normalizer_ignores_terminal_punctuation(self):
        self.assertEqual(self.scoring.normalize_text("The answer is A."), "a")
        self.assertEqual(self.scoring.normalize_text("Final answer: 3.14."), "3.14")

    def test_bbh_uses_normalized_final_text(self):
        example = self.scoring.prepare_example("bbh_logical_deduction", {
            "input": "A is before B. B is before C. Who is first?",
            "target": "A",
        })
        self.assertEqual(example.answer_type, "text")
        self.assertTrue(self.runner.score_output(example, "The answer is A.")["correct"])

    def test_chartqa_accepts_five_percent_numeric_tolerance(self):
        example = self.scoring.prepare_example("chartqa", {
            "query": "What is the approximate value?",
            "label": ["100"],
            "image": object(),
        })
        self.assertTrue(self.runner.score_output(example, "105")["correct"])
        self.assertFalse(self.runner.score_output(example, "106")["correct"])
        self.assertEqual(example.extra["accepted_answers"], ["100"])

    def test_generation_errors_are_excluded_from_accuracy(self):
        rows = [
            {"passage": "A passage.", "question": "Is it a passage?", "answer": True},
            {"passage": "Another passage.", "question": "Is this another passage?", "answer": True},
        ]
        calls = {"count": 0}

        def flaky_generate(messages, max_tokens, image=None):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("temporary endpoint failure")
            return "A"

        with tempfile.TemporaryDirectory() as temp, patch.object(
            self.runner, "load_examples", return_value=rows
        ):
            result = self.runner.run_qa_benchmark({
                "benchmark": "boolq", "max_samples": 2, "runtime": "ollama",
                "model": "test-model",
            }, Path(temp), flaky_generate)

        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["scored_total"], 1)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["score"], 100.0)
        self.assertEqual(result["coverage_rate"], 50.0)

    def test_all_generation_errors_produce_unavailable_score_not_zero(self):
        rows = [
            {"passage": "A passage.", "question": "Is it a passage?", "answer": True},
            {"passage": "Another passage.", "question": "Is it another passage?", "answer": True},
        ]

        def failed_generate(messages, max_tokens, image=None):
            raise RuntimeError("endpoint unavailable")

        with tempfile.TemporaryDirectory() as temp, patch.object(
            self.runner, "load_examples", return_value=rows
        ):
            result = self.runner.run_qa_benchmark({
                "benchmark": "boolq", "max_samples": 2, "runtime": "ollama",
                "model": "test-model",
            }, Path(temp), failed_generate)

        self.assertIsNone(result["score"])
        self.assertEqual(result["scored_total"], 0)
        self.assertEqual(result["coverage_rate"], 0.0)
        self.assertTrue(any("No answers could be parsed" in warning for warning in result["warnings"]))

    def test_suite_runs_selected_benchmarks_and_keeps_scores_separate(self):
        rows = {
            "boolq": [{
                "passage": "A short passage.",
                "question": "Is this a passage?",
                "answer": True,
            }],
            "bbh_logical_deduction": [{
                "input": "A is first.",
                "target": "A",
            }],
        }

        def fake_generate(messages, max_tokens, image=None):
            prompt = messages[0]["content"]
            return "A" if prompt.startswith("Answer the yes-or-no") else "The answer is A."

        with tempfile.TemporaryDirectory() as temp, patch.object(
            self.runner, "load_examples", side_effect=lambda benchmark, limit: rows[benchmark]
        ):
            result = self.runner.run_suite({
                "benchmarks": ["boolq", "bbh_logical_deduction"],
                "max_samples": 10,
                "runtime": "ollama",
                "model": "test-model",
            }, Path(temp), generate=fake_generate)

            self.assertEqual(result["completed"], 2)
            self.assertEqual(result["failed"], 0)
            self.assertEqual([row["score"] for row in result["benchmarks"]], [100.0, 100.0])
            self.assertTrue((Path(temp) / "predictions" / "boolq.jsonl").exists())
            self.assertTrue((Path(temp) / "predictions" / "bbh_logical_deduction.jsonl").exists())
            self.assertEqual(result["requested_samples_per_benchmark"], 10)
            self.assertIn("sample_seed", result)
            self.assertEqual([item["benchmark"] for item in result["benchmark_manifest"]],
                             ["boolq", "bbh_logical_deduction"])
            self.assertTrue(result["started_at"] <= result["finished_at"])
            self.assertIn("not converted to zero", result["score_policy"])

    def test_mlx_vlm_architecture_detection(self):
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "mistral3"
            model.mkdir()
            (model / "config.json").write_text(
                '{"model_type":"mistral3","architectures":["Mistral3ForConditionalGeneration"]}',
                encoding="utf-8",
            )
            self.assertTrue(self.runner._is_mlx_vlm_checkpoint(str(model)))

            text_model = Path(temp) / "qwen"
            text_model.mkdir()
            (text_model / "config.json").write_text(
                '{"model_type":"qwen2","architectures":["Qwen2ForCausalLM"]}',
                encoding="utf-8",
            )
            self.assertFalse(self.runner._is_mlx_vlm_checkpoint(str(text_model)))

    def test_swebench_registry_includes_lite_and_verified(self):
        self.assertIn("swebench_lite", self.runner.SUPPORTED_BENCHMARKS)
        self.assertIn("swebench_verified", self.runner.SUPPORTED_BENCHMARKS)
        self.assertEqual(self.runner.BENCHMARKS["swebench_lite"]["max_samples"], 300)
        self.assertEqual(self.runner.BENCHMARKS["swebench_verified"]["max_samples"], 500)

    def test_swebench_patch_extractor_handles_fenced_diff(self):
        patch = "diff --git a/example.py b/example.py\n--- a/example.py\n+++ b/example.py\n@@ -1 +1 @@\n-a\n+b"
        fence = chr(96) * 3
        self.assertEqual(self.runner._swebench_patch(fence + "diff\n" + patch + "\n" + fence), patch)

    def test_swebench_patch_extractor_rejects_non_patch_text(self):
        self.assertEqual(self.runner._swebench_patch("Here is the fix in prose."), "")

    def test_humaneval_extracts_python_fences(self):
        fence = chr(96) * 3
        output = fence + "python\n    return 7\n" + fence
        code = self.runner._human_eval_code(output, "def f():\n")
        self.assertEqual(code, "    return 7")

    def test_humaneval_runs_in_local_restricted_python(self):
        row = {
            "prompt": "def f():\n",
            "test": "def check(candidate):\n    assert candidate() == 7",
            "entry_point": "f",
        }
        passed, detail = self.runner._run_humaneval_test(row, "    return 7")
        self.assertTrue(passed, detail)

    def test_humaneval_blocks_unsafe_imports(self):
        row = {
            "prompt": "def f():\n",
            "test": "def check(candidate):\n    assert candidate() == 7",
            "entry_point": "f",
        }
        passed, detail = self.runner._run_humaneval_test(row, "    import os\n    return 7")
        self.assertFalse(passed)
        self.assertIn("not allowed", detail)

    def test_gdpval_benchmark_is_registered(self):
        self.assertIn("gdpval", self.runner.SUPPORTED_BENCHMARKS)
        spec = self.runner.BENCHMARKS["gdpval"]
        self.assertEqual(spec["runner"], "gdpval")
        self.assertEqual(spec["public_task_count"], 220)
        self.assertEqual(spec["full_research_task_count"], 1320)

    def test_new_coding_benchmarks_are_registered(self):
        self.assertIn("swebench_full", self.runner.SUPPORTED_BENCHMARKS)
        self.assertIn("bigcodebench", self.runner.SUPPORTED_BENCHMARKS)
        self.assertEqual(self.runner.BENCHMARKS["swebench_full"]["runner"], "swebench")
        self.assertEqual(self.runner.BENCHMARKS["bigcodebench"]["split"], "v0.1.4")


    def test_livecodebench_registry_and_test_case_parser(self):
        self.assertIn("livecodebench", self.runner.SUPPORTED_BENCHMARKS)
        self.assertEqual(self.runner.BENCHMARKS["livecodebench"]["split"], "v6")
        cases = self.runner._livecodebench_cases('{"inputs":["1\\n","2\\n"],"outputs":["1\\n","2\\n"]}')
        self.assertEqual(cases, [("1" + chr(10), "1" + chr(10)), ("2" + chr(10), "2" + chr(10))])

    def test_livecodebench_filters_non_python_and_starter_code_tasks(self):
        supported = {
            "question_content": "Read an integer and print it.",
            "private_test_cases": '{"inputs":["1"],"outputs":["1"]}',
            "metadata": '{"language":"python"}',
            "starter_code": "",
        }
        self.assertTrue(self.runner._livecodebench_supported(supported))
        self.assertFalse(self.runner._livecodebench_supported(dict(supported, metadata='{"language":"cpp"}')))
        self.assertFalse(self.runner._livecodebench_supported(dict(supported, starter_code="class Solution:")))

    def test_livecodebench_runner_checks_stdin_stdout(self):
        passed, detail = self.runner._run_livecodebench_case(
            "value = input()" + chr(10) + "print(int(value) * 2)" + chr(10), "21" + chr(10)
        )
        self.assertTrue(passed, detail.strip())
        self.assertEqual(detail.strip(), "42")

    def test_bigcodebench_filters_unknown_dependency_tasks(self):
        supported = {
            "entry_point": "task_func",
            "complete_prompt": "def task_func():\n",
            "test": "import unittest\nclass Test(unittest.TestCase):\n    pass",
            "libs": "['math', 'itertools']",
        }
        unsupported = dict(supported, libs="['numpy']")
        self.assertTrue(self.runner._bigcodebench_supported(supported))
        self.assertFalse(self.runner._bigcodebench_supported(unsupported))

    def test_bigcodebench_restricted_runner_executes_unit_tests(self):
        solution = "def task_func(value=2):\n    return value * 2\n"
        tests = (
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def test_value(self):\n"
            "        self.assertEqual(task_func(3), 6)\n"
        )
        passed, detail = self.runner._run_bigcodebench_test(solution, tests)
        self.assertTrue(passed, detail)

    def test_bigcodebench_runner_blocks_private_attribute_access(self):
        solution = "def task_func():\n    return ().__class__\n"
        passed, detail = self.runner._run_bigcodebench_test(solution, "import unittest\n")
        self.assertFalse(passed)
        self.assertIn("private", detail.lower())



if __name__ == "__main__":
    unittest.main()

"""Offline regression tests for Forge's expanded benchmark suite."""
import importlib.util
import sys
import tempfile
import types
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



class GradingPolicyTests(unittest.TestCase):
    """Regression tests for grading fixes: what is excluded, what counts as wrong, and why."""

    @classmethod
    def setUpClass(cls):
        cls.scoring = load("bench_scoring")
        cls.runner = load("benchmark_eval")

    def _fake_datasets(self, rows):
        class FakeRows(list):
            def shuffle(self, seed=None):
                return self

            def select(self, indices):
                return [self[i] for i in indices]

        module = types.ModuleType("datasets")
        module.load_dataset = lambda *args, **kwargs: FakeRows(rows)
        return patch.dict(sys.modules, {"datasets": module})

    def test_humaneval_grades_full_function_answers(self):
        row = {"prompt": "def f(x):\n    \"\"\"doc\"\"\"\n", "test": "def check(c):\n    assert c(2) == 4\n", "entry_point": "f"}
        passed, detail = self.runner._run_humaneval_test(row, "def f(x):\n    return x * 2\n")
        self.assertTrue(passed, detail)

    def test_humaneval_allows_top_level_allowed_import(self):
        row = {"prompt": "def f(x):\n    \"\"\"doc\"\"\"\n", "test": "def check(c):\n    assert c(2) == 4\n", "entry_point": "f"}
        passed, detail = self.runner._run_humaneval_test(row, "import math\ndef f(x):\n    return math.floor(x) * 2\n")
        self.assertTrue(passed, detail)

    def test_mbpp_model_code_failures_are_wrong_answers_not_errors(self):
        row = {"test_list": ["assert f(2) == 4"], "test_setup_code": ""}
        self.assertFalse(self.runner._run_mbpp_tests(row, "def f(x:")[0])
        self.assertFalse(self.runner._run_mbpp_tests(row, "import os\ndef f(x):\n    return 2 * x")[0])
        self.assertFalse(self.runner._run_mbpp_tests(row, "def f(x):\n    while True:\n        pass\n", timeout=2)[0])
        self.assertTrue(self.runner._run_mbpp_tests(row, "def f(x):\n    return x * 2")[0])

    def test_mbpp_run_scores_model_syntax_errors_as_wrong(self):
        rows = [{"text": "Double a number.", "test_list": ["assert f(2) == 4"], "test_setup_code": ""},
                {"text": "Double a number.", "test_list": ["assert f(2) == 4"], "test_setup_code": ""}]

        def generate(messages, max_tokens, image=None):
            return "def f(x:" if messages else ""

        with tempfile.TemporaryDirectory() as temp, self._fake_datasets(rows):
            result = self.runner.run_mbpp_benchmark({
                "max_samples": 2, "runtime": "ollama", "model": "test-model",
                "predictions_file": "mbpp.jsonl",
            }, Path(temp), generate)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["scored_total"], 2)
        self.assertEqual(result["correct"], 0)
        self.assertEqual(result["score"], 0.0)

    def test_mbpp_run_excludes_only_failed_generations(self):
        rows = [{"text": "Double a number.", "test_list": ["assert f(2) == 4"], "test_setup_code": ""},
                {"text": "Double a number.", "test_list": ["assert f(2) == 4"], "test_setup_code": ""}]
        calls = {"count": 0}

        def generate(messages, max_tokens, image=None):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("temporary endpoint failure")
            return "def f(x):\n    return x * 2"

        with tempfile.TemporaryDirectory() as temp, self._fake_datasets(rows):
            result = self.runner.run_mbpp_benchmark({
                "max_samples": 2, "runtime": "ollama", "model": "test-model",
                "predictions_file": "mbpp.jsonl",
            }, Path(temp), generate)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["scored_total"], 1)
        self.assertEqual(result["score"], 100.0)

    def test_consecutive_generation_failures_stop_coding_runs(self):
        rows = [{"text": "t", "test_list": ["assert True"], "test_setup_code": ""} for _ in range(10)]

        def failed(messages, max_tokens, image=None):
            raise RuntimeError("endpoint down")

        with tempfile.TemporaryDirectory() as temp, self._fake_datasets(rows):
            with self.assertRaisesRegex(RuntimeError, "Stopped after"):
                self.runner.run_mbpp_benchmark({
                    "max_samples": 10, "runtime": "ollama", "model": "test-model",
                    "predictions_file": "mbpp.jsonl",
                }, Path(temp), failed)

    def test_text_answers_are_graded_on_the_extracted_final_answer(self):
        example = self.scoring.prepare_example("chartqa", {"query": "q", "label": ["100"], "image": object()})
        self.assertTrue(self.runner.score_output(example, "The value is 104.")["correct"])
        self.assertFalse(self.runner.score_output(example, "The value is 106.")["correct"])

    def test_qa_subject_scores_exclude_generation_errors(self):
        rows = [
            {"question": "Q1?", "choices": ["x", "y"], "answer": 0, "subject": "physics"},
            {"question": "Q2?", "choices": ["x", "y"], "answer": 0, "subject": "physics"},
        ]
        calls = {"count": 0}

        def flaky(messages, max_tokens, image=None):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("temporary")
            return "A"

        with tempfile.TemporaryDirectory() as temp, patch.object(self.runner, "load_examples", return_value=rows):
            result = self.runner.run_qa_benchmark({
                "benchmark": "mmlu", "max_samples": 2, "runtime": "ollama", "model": "test-model",
            }, Path(temp), flaky)
        self.assertEqual(result["score"], 100.0)
        self.assertEqual(result["by_subject"]["physics"]["total"], 1)

    def test_fraction_and_list_numbers_parse_correctly(self):
        self.assertEqual(self.scoring.parse_number(r"Final: \boxed{\frac{3}{4}}").value, "0.75")
        self.assertEqual(self.scoring.parse_number("Values 2,3").value, "3")
        self.assertEqual(self.scoring.parse_number("Total is 1,234").value, "1234")

    def test_paired_comparison_excludes_errored_examples(self):
        a = [{"index": i, "expected": "A", "correct": True, "parse": "exact"} for i in range(4)]
        b = [{"index": i, "expected": "A", "correct": i % 2 == 0, "parse": "error" if i == 3 else "exact"} for i in range(4)]
        result = self.scoring.compare_predictions(a, b)
        self.assertEqual(result["paired_examples"], 3)
        self.assertEqual(result["errored_examples_excluded"], 1)

    def test_paired_comparison_interval_uses_sample_variance(self):
        import math
        n, a_only, b_only = 100, 20, 10
        # Build explicit pairs: 20 A-only, 10 B-only, 70 concordant.
        a = [{"index": i, "expected": "A", "correct": i < 20 or 30 <= i < 70, "parse": "exact"} for i in range(n)]
        b = [{"index": i, "expected": "A", "correct": 20 <= i < 30 or 30 <= i < 70, "parse": "exact"} for i in range(n)]
        result = self.scoring.compare_predictions(a, b)
        s2 = (a_only + b_only - (a_only - b_only) ** 2 / n)
        expected_half = 1.96 * math.sqrt(s2 / (n * (n - 1)))
        low, high = result["difference_ci95_points"]
        self.assertAlmostEqual((high - low) / 2, 100 * expected_half, places=2)



class SweBenchGradingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = load("benchmark_eval")

    def test_failed_generations_are_excluded_from_the_harness_run(self):
        import json as _json
        rows = [{"instance_id": "repo__a-1", "repo": "r/a", "base_commit": "c1", "problem_statement": "bug"},
                {"instance_id": "repo__b-2", "repo": "r/b", "base_commit": "c2", "problem_statement": "bug"}]
        calls = {"count": 0}

        def generate(messages, max_tokens, image=None):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("temporary endpoint failure")
            return "diff --git a/x b/x\n--- a/x\n+++ b/x\n"

        seen = {}

        def fake_harness(command, cwd, stdout, stderr, text, check):
            tail = command[command.index("--instance_ids") + 1:]
            seen["instance_ids"] = tail[:next(i for i, arg in enumerate(tail) if arg.startswith("--"))]
            report = Path(cwd) / "logs" / "evaluation" / "forge-t1-swebench_lite" / "results.json"
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(_json.dumps({"resolved_instances": 1, "total_instances": 1}), encoding="utf-8")
            return types.SimpleNamespace(returncode=0)

        docker_module = types.ModuleType("docker")
        docker_module.from_env = lambda: types.SimpleNamespace(ping=lambda: True)
        datasets_module = types.ModuleType("datasets")
        datasets_module.load_dataset = lambda *a, **k: type("R", (list,), {"shuffle": lambda self, seed=None: self, "select": lambda self, idx: [self[i] for i in idx]})(rows)

        with tempfile.TemporaryDirectory() as temp, \
                patch("shutil.which", return_value="/usr/bin/docker"), \
                patch.dict(sys.modules, {"docker": docker_module, "datasets": datasets_module}), \
                patch.object(self.runner.subprocess, "run", side_effect=fake_harness):
            result = self.runner.run_swebench_benchmark({
                "benchmark": "swebench_lite", "id": "t1", "max_samples": 2,
                "runtime": "ollama", "model": "test-model",
            }, Path(temp), generate)
        self.assertEqual(seen["instance_ids"], ["repo__b-2"])
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["scored_total"], 1)
        self.assertEqual(result["score"], 100.0)



if __name__ == "__main__":
    unittest.main()

"""Regression tests for the repository review (scorer, log parsing, training data, exports, comparisons).

Offline: no MLX, no CUDA, no network, no Hugging Face downloads. Run from the project root:
    python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import stat
import sys
import tempfile
import types
import unittest
import uuid
from pathlib import Path
from unittest import mock

import os as _os, tempfile as _tempfile
if not _os.environ.get("FORGE_DATA_DIR"):  # never write test data into the real workspace
    import atexit as _atexit, shutil as _shutil
    _os.environ["FORGE_DATA_DIR"] = _tempfile.mkdtemp(prefix="forge-test-data-")
    _atexit.register(_shutil.rmtree, _os.environ["FORGE_DATA_DIR"], True)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(name: str):
    """Import a project module by file name, fresh each time (mirrors tests/test_forge.py)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

class ChoiceParsingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = load("bench_scoring")

    def parse(self, text, letters="ABCD"):
        return self.s.parse_choice(text, letters)

    def test_prose_capital_a_is_not_an_answer(self):
        # Regression: the old scorer uppercased the text and matched the article "A".
        self.assertEqual(self.parse("A cat sat on the mat").letter, "")

    def test_option_mention_does_not_beat_final_answer(self):
        # Regression: "option A ... it's B" used to score A.
        self.assertEqual(self.parse("I considered option A, but I think it's B").letter, "")
        self.assertEqual(self.parse("I considered option A.\nAnswer: B").letter, "B")

    def test_explicit_marker_wins_over_last_line(self):
        self.assertEqual(self.parse("Answer: C\nD").letter, "C")

    def test_markdown_and_parentheses(self):
        self.assertEqual(self.parse("**Answer: B**").letter, "B")
        self.assertEqual(self.parse("The answer is (c)").letter, "C")
        self.assertEqual(self.parse("(D).").letter, "D")

    def test_lowercase_marker_needs_delimiter(self):
        self.assertEqual(self.parse("Answer: a bit unsure").letter, "")
        self.assertEqual(self.parse("answer is b.").letter, "B")

    def test_thinking_block_is_ignored_when_closed(self):
        self.assertEqual(self.parse("<think>weigh A vs B</think>\nFinal answer: D").letter, "D")

    def test_unclosed_thinking_is_truncated_not_guessed(self):
        result = self.parse("<think>maybe A or B")
        self.assertEqual((result.letter, result.method), ("", "truncated"))

    def test_letters_outside_valid_range_are_rejected(self):
        self.assertEqual(self.parse("E", "ABCD").letter, "")
        self.assertEqual(self.parse("C", "ABC").letter, "C")

    def test_method_is_reported(self):
        self.assertEqual(self.parse("The answer is C.").method, "marker")
        self.assertEqual(self.parse("Reasoning\nB").method, "last_line")
        self.assertEqual(self.parse("no idea").method, "unparsed")


class NumberParsingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = load("bench_scoring")

    def test_canonical_forms_compare_equal(self):
        self.assertTrue(self.s.numbers_equal("12.0", "12"))
        self.assertTrue(self.s.numbers_equal("0.50", "0.5"))
        self.assertTrue(self.s.numbers_equal("1,000", "1000"))
        self.assertTrue(self.s.numbers_equal("$18", "18"))
        self.assertFalse(self.s.numbers_equal("", ""))
        self.assertFalse(self.s.numbers_equal("12", "13"))

    def test_boxed_answer(self):
        self.assertEqual(self.s.normalize_number("\\boxed{\\$1,000}"), "1000")

    def test_hash_marker_beats_later_numbers(self):
        self.assertEqual(self.s.normalize_number("#### 9 and then 4 more"), "9")

    def test_answer_marker(self):
        self.assertEqual(self.s.parse_number("Answer is 7.5 units").method, "marker")
        self.assertEqual(self.s.normalize_number("Answer is 7.5 units"), "7.5")

    def test_reasoning_block_is_ignored(self):
        self.assertEqual(self.s.normalize_number("<think>maybe 5</think> #### 9"), "9")
        self.assertEqual(self.s.parse_number("<think>never closed 7").method, "truncated")

    def test_no_number_is_unparsed(self):
        self.assertEqual(self.s.parse_number("nothing here").method, "unparsed")


class PromptAndGoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = load("bench_scoring")

    def test_arc_letter_labels(self):
        row = {"question": "Q", "choices": {"label": ["A", "B", "C", "D"], "text": ["a", "b", "c", "d"]}, "answerKey": "C"}
        example = self.s.prepare_example("arc_challenge", row)
        self.assertEqual(example.gold, "C")
        self.assertEqual(example.valid_letters, "ABCD")

    def test_arc_numeric_labels_map_to_letters(self):
        # Regression: rows labelled 1-4 used to be graded against letters and never matched.
        row = {"question": "Q", "choices": {"label": ["1", "2", "3", "4"], "text": ["a", "b", "c", "d"]}, "answerKey": "3"}
        self.assertEqual(self.s.prepare_example("arc_challenge", row).gold, "C")

    def test_arc_unknown_key_is_an_error(self):
        with self.assertRaises(ValueError):
            self.s.arc_gold_index("Z", ["A", "B"])

    def test_hellaswag_label_string_and_prompt(self):
        row = {"ctx": "Scenario", "endings": ["x", "y", "z", "w"], "label": "2"}
        example = self.s.prepare_example("hellaswag", row)
        self.assertEqual(example.gold, "C")
        self.assertIn("C. z", example.prompt)

    def test_mmlu_integer_and_subject(self):
        row = {"question": "Q", "choices": ["a", "b", "c", "d"], "answer": 3, "subject": "high_school_physics"}
        example = self.s.prepare_example("mmlu", row)
        self.assertEqual((example.gold, example.subject), ("D", "high school physics"))
        self.assertIn("high school physics", example.prompt)

    def test_gpqa_option_order_is_deterministic(self):
        row = {"Question": "Why?", "Correct Answer": "right", "Incorrect Answer 1": "w1", "Incorrect Answer 2": "w2", "Incorrect Answer 3": "w3"}
        first = self.s.prepare_example("gpqa_diamond", row)
        second = self.s.prepare_example("gpqa_diamond", row)
        self.assertEqual(first.gold, second.gold)
        self.assertEqual(first.prompt, second.prompt)
        self.assertIn(first.gold + ". right", first.prompt)

    def test_gsm8k_gold_is_canonical(self):
        row = {"question": "2+2?", "answer": "She had 4 apples.\n#### 1,004"}
        example = self.s.prepare_example("gsm8k", row)
        self.assertEqual((example.answer_type, example.gold), ("number", "1004"))

    def test_gsm8k_missing_answer_is_rejected(self):
        with self.assertRaises(ValueError):
            self.s.prepare_example("gsm8k", {"question": "q", "answer": "no marker"})

    def test_unknown_benchmark(self):
        with self.assertRaises(ValueError):
            self.s.prepare_example("nope", {})


class StatisticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = load("bench_scoring")

    def test_wilson_matches_reference(self):
        low, high = self.s.wilson_interval(50, 100)
        self.assertAlmostEqual(low, 0.4038, places=3)
        self.assertAlmostEqual(high, 0.5962, places=3)

    def test_wilson_edges_stay_in_range(self):
        self.assertEqual(self.s.wilson_interval(0, 0), (0.0, 0.0))
        low, high = self.s.wilson_interval(0, 20)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0)
        low, high = self.s.wilson_interval(20, 20)
        self.assertLess(low, 1.0)
        self.assertEqual(high, 1.0)
        with self.assertRaises(ValueError):
            self.s.wilson_interval(5, 4)

    def test_mcnemar_reference_values(self):
        self.assertAlmostEqual(self.s.mcnemar_exact_p(10, 2), 0.0386, places=3)
        self.assertEqual(self.s.mcnemar_exact_p(5, 5), 1.0)
        self.assertEqual(self.s.mcnemar_exact_p(0, 0), 1.0)

    def test_compare_predictions_paired(self):
        a = [{"index": i, "expected": "A", "correct": i < 8} for i in range(10)]
        b = [{"index": i, "expected": "A", "correct": i < 5} for i in range(10)]
        stats = self.s.compare_predictions(a, b)
        self.assertEqual(stats["paired_examples"], 10)
        self.assertEqual((stats["a_only_correct"], stats["b_only_correct"]), (3, 0))
        self.assertAlmostEqual(stats["difference_points"], 30.0)
        # Exact two-sided McNemar with 3 discordant pairs, all on one side: 2 * 0.5**3 = 0.25.
        self.assertAlmostEqual(stats["p_value"], 0.25)

    def test_compare_predictions_counts_mismatched_items(self):
        # Index 0 has a different gold label in the other run, index 1 is missing there,
        # index 2 is a clean pair. Only index 2 should be compared.
        a = [
            {"index": 0, "expected": "A", "correct": True},
            {"index": 1, "expected": "A", "correct": True},
            {"index": 2, "expected": "C", "correct": True},
        ]
        b = [
            {"index": 0, "expected": "B", "correct": True},
            {"index": 2, "expected": "C", "correct": False},
        ]
        stats = self.s.compare_predictions(a, b)
        self.assertEqual(stats["paired_examples"], 1)
        self.assertEqual(stats["unmatched_examples"], 2)
        self.assertEqual(stats["b_only_correct"], 0)
        self.assertEqual(stats["a_only_correct"], 1)

    def test_compare_predictions_without_shared_examples_is_an_error(self):
        with self.assertRaises(ValueError):
            self.s.compare_predictions([{"index": 5, "expected": "A", "correct": True}], [])

    def test_variance_is_non_negative_for_identical_runs(self):
        rows = [{"index": i, "expected": "A", "correct": bool(i % 2)} for i in range(6)]
        stats = self.s.compare_predictions(rows, rows)
        self.assertEqual(stats["difference_points"], 0.0)
        self.assertTrue(all(not math.isnan(x) for x in stats["difference_ci95_points"]))


# ---------------------------------------------------------------------------
# Benchmark runner (end to end, with a stubbed model and stubbed dataset)
# ---------------------------------------------------------------------------

class BenchmarkRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = load("benchmark_eval")

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="forge-eval-test-"))

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def arc_rows(self, n):
        return [{"question": "Q%d" % i, "choices": {"label": ["A", "B", "C", "D"], "text": ["a", "b", "c", "d"]}, "answerKey": "B"} for i in range(n)]

    def request(self, benchmark, n, **extra):
        return {"benchmark": benchmark, "max_samples": n, "runtime": "stub", "model": "stub-model", "output": str(self.folder / "evaluation.json"), **extra}

    def test_scores_items_and_writes_predictions(self):
        rows = self.arc_rows(4)
        with mock.patch.object(self.bench, "load_examples", lambda b, n: rows[:n]):
            result = self.bench.run_qa_benchmark(self.request("arc_challenge", 4), self.folder, lambda messages, max_tokens: "B")
        self.assertEqual((result["correct"], result["total"], result["score"]), (4, 4, 100.0))
        self.assertLessEqual(result["ci95_low"], result["score"])
        self.assertGreaterEqual(result["ci95_high"], result["score"])
        lines = [json.loads(line) for line in (self.folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 4)
        self.assertEqual({line["index"] for line in lines}, {0, 1, 2, 3})
        self.assertTrue(all(line["correct"] and line["expected"] == "B" for line in lines))
        self.assertEqual(result["prompt_version"], load("bench_scoring").PROMPT_VERSION)
        self.assertEqual(result["decoding"], "greedy")

    def test_default_token_budgets_and_override(self):
        seen = []
        rows = self.arc_rows(1)

        def generate(messages, max_tokens):
            seen.append(max_tokens)
            return "B"

        with mock.patch.object(self.bench, "load_examples", lambda b, n: rows):
            self.bench.run_qa_benchmark(self.request("arc_challenge", 1), self.folder, generate)
            self.bench.run_qa_benchmark(self.request("arc_challenge", 1, max_new_tokens=900), self.folder, generate)
        self.assertEqual(seen, [self.bench.DEFAULT_MAX_NEW_TOKENS["choice"], 900])

    def test_item_errors_are_counted_and_run_continues(self):
        rows = self.arc_rows(6)

        def generate(messages, max_tokens):
            if "Q2" in messages[0]["content"]:
                raise RuntimeError("HTTP 500 from endpoint")
            return "B"

        with mock.patch.object(self.bench, "load_examples", lambda b, n: rows):
            result = self.bench.run_qa_benchmark(self.request("arc_challenge", 6), self.folder, generate)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["correct"], 5)
        self.assertTrue(any("failed" in w for w in result["warnings"]))

    def test_consecutive_failures_stop_the_run(self):
        rows = self.arc_rows(20)

        def generate(messages, max_tokens):
            raise RuntimeError("HTTP 401 from endpoint. Check the API key.")

        with mock.patch.object(self.bench, "load_examples", lambda b, n: rows):
            with self.assertRaises(RuntimeError) as ctx:
                self.bench.run_qa_benchmark(self.request("arc_challenge", 20), self.folder, generate)
        self.assertIn("failed requests in a row", str(ctx.exception))
        self.assertIn("API key", str(ctx.exception))

    def test_high_unparsed_rate_produces_a_warning(self):
        rows = self.arc_rows(10)
        with mock.patch.object(self.bench, "load_examples", lambda b, n: rows):
            result = self.bench.run_qa_benchmark(self.request("arc_challenge", 10), self.folder, lambda m, t: "I am not sure.")
        self.assertEqual(result["unparsed"], 10)
        self.assertTrue(any("unparsed" in w for w in result["warnings"]))

    def test_truncated_reasoning_is_reported(self):
        rows = self.arc_rows(2)
        with mock.patch.object(self.bench, "load_examples", lambda b, n: rows):
            result = self.bench.run_qa_benchmark(self.request("arc_challenge", 2), self.folder, lambda m, t: "<think>still going")
        self.assertEqual(result["truncated"], 2)
        self.assertTrue(any("<think>" in w for w in result["warnings"]))

    def test_mmlu_breaks_results_down_by_subject(self):
        rows = [
            {"question": "Q", "choices": ["a", "b", "c", "d"], "answer": 0, "subject": "anatomy"},
            {"question": "Q", "choices": ["a", "b", "c", "d"], "answer": 1, "subject": "anatomy"},
            {"question": "Q", "choices": ["a", "b", "c", "d"], "answer": 2, "subject": "astronomy"},
        ]
        answers = iter(["A", "A", "A"])
        with mock.patch.object(self.bench, "load_examples", lambda b, n: rows):
            result = self.bench.run_qa_benchmark(self.request("mmlu", 3), self.folder, lambda m, t: next(answers))
        self.assertEqual(result["by_subject"]["anatomy"], {"correct": 1, "total": 2, "score": 50.0})
        self.assertEqual(result["by_subject"]["astronomy"]["correct"], 0)

    def test_gsm8k_numeric_scoring(self):
        rows = [{"question": "q", "answer": "work\n#### 42"}, {"question": "q2", "answer": "work\n#### 7"}]
        outputs = iter(["So it is 42.0", "#### 8"])
        with mock.patch.object(self.bench, "load_examples", lambda b, n: rows):
            result = self.bench.run_qa_benchmark(self.request("gsm8k", 2), self.folder, lambda m, t: next(outputs))
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["max_new_tokens"], self.bench.DEFAULT_MAX_NEW_TOKENS["number"])

    def test_main_end_to_end_writes_result_and_stdout_line(self):
        rows = self.arc_rows(2)
        request = self.request("arc_challenge", 2, runtime="openai_compatible", endpoint="http://127.0.0.1:9", api_key="k")
        with mock.patch.object(self.bench, "load_examples", lambda b, n: rows), \
                mock.patch.object(self.bench, "build_generator", lambda r: (lambda m, t: "B")), \
                mock.patch("sys.stdin", __import__("io").StringIO(json.dumps(request))), \
                mock.patch("sys.stdout", __import__("io").StringIO()) as out:
            code = self.bench.main()
        self.assertEqual(code, 0)
        self.assertIn("FORGE_RESULT", out.getvalue())
        saved = json.loads((self.folder / "evaluation.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["score"], 100.0)
        self.assertEqual(saved["decoding"], "greedy")


# ---------------------------------------------------------------------------
# Log parsing (training, workers, benchmarks)
# ---------------------------------------------------------------------------

class LogParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = load("server")

    def job(self, **extra):
        return {"iterations": 100, "progress": 0, "step": 0, **extra}

    def test_legacy_mlx_train_line(self):
        job = self.job()
        self.server.apply_log_line(job, "Iter 10: Train loss 2.345, Learning Rate 1.000e-05, It/sec 0.512, Tokens/sec 456.789, Trained Tokens 1234, Peak mem 4.5 GB")
        self.assertEqual((job["step"], job["loss"], job["progress"]), (10, "2.345", 10))
        self.assertAlmostEqual(job["tokens_per_second"], 456.789)
        self.assertEqual(job["trained_tokens"], 1234)
        self.assertFalse(job["trained_tokens_approximate"])
        self.assertEqual(job["peak_memory"], "4.5 GB")

    def test_resume_token_count_includes_the_parent_run(self):
        job = self.job(trained_tokens_offset=500, trained_tokens_offset_approximate=False)
        self.server.apply_log_line(job, "Iter 10: Train loss 2.345, Trained Tokens 1,234")
        self.assertEqual(job["trained_tokens"], 1734)
        self.assertFalse(job["trained_tokens_approximate"])

    def test_legacy_validation_loss_does_not_overwrite_train_loss(self):
        job = self.job(loss="2.000")
        self.server.apply_log_line(job, "Iter 200: Val loss 1.875, Val took 3.2s")
        self.assertEqual(job["val_loss"], "1.875")
        self.assertEqual(job["loss"], "2.000")

    def test_current_mlx_table_rows(self):
        # mlx-lm 0.30+ prints a table, not "Iter N: Train loss" text. Regression: progress and loss stopped updating.
        job = self.job()
        self.server.apply_log_line(job, "\x1b[1m  100\x1b[0m    2.345 ▼    1,234    12.3k")
        # Progress stays at 99 until the process exits; the finished state sets 100.
        self.assertEqual((job["step"], job["loss"], job["progress"]), (100, "2.345", 99))
        self.assertEqual(job["tokens_per_second"], 1234.0)
        self.assertEqual(job["trained_tokens"], 12300)
        self.assertTrue(job["trained_tokens_approximate"])
        self.server.apply_log_line(job, "  200    val 1.901    1.23s")
        self.assertEqual((job["step"], job["val_loss"]), (200, "1.901"))

    def test_table_header_and_noise_are_ignored(self):
        job = self.job()
        for line in ["  Iter   Train Loss   Tok/s   Trained Tok", "", "Loading model weights", "Saved adapter weights"]:
            self.server.apply_log_line(job, line)
        self.assertEqual(job["step"], 0)
        self.assertNotIn("loss", job)

    def test_forge_cuda_worker_line(self):
        job = self.job()
        self.server.apply_log_line(job, "Iter 5/100 loss=1.2345")
        self.assertEqual((job["step"], job["loss"], job["progress"]), (5, "1.2345", 5))

    def test_forge_progress_and_results(self):
        job = self.job()
        self.server.apply_log_line(job, "FORGE_PROGRESS 35 Patch generation complete")
        self.assertEqual((job["progress"], job["current_stage"]), (35, "Patch generation complete"))
        self.server.apply_log_line(job, 'FORGE_RESULT {"score": 42.5, "correct": 17, "total": 40}')
        self.assertEqual(job["results"]["score"], 42.5)

    def test_live_accuracy_from_benchmark_progress(self):
        job = self.job()
        self.server.apply_log_line(job, "Iter 15/100 · accuracy 61.5% · errors 0")
        self.assertEqual(job["live_accuracy"], 61.5)
        self.assertEqual(job["step"], 15)

    def test_remote_and_local_share_one_parser(self):
        # Both code paths call apply_log_line; the remote code no longer has its own regexes.
        source = (ROOT / "server.py").read_text(encoding="utf-8")
        # Both job runners call _apply_line (which adds history), and _apply_line is the only caller of the parser.
        self.assertEqual(source.count("_apply_line(JOBS[job_id]") + source.count("_apply_line(job, line)"), 2)
        self.assertEqual(source.count("apply_log_line(job, line)"), 1)


# ---------------------------------------------------------------------------
# Training data planning, vision splits, and CPT leakage
# ---------------------------------------------------------------------------

def _body(**overrides):
    base = dict(training_mode="sft", validation_fraction=0.0, seed=7, max_seq_length=None, compute_target="local")
    base.update(overrides)
    return types.SimpleNamespace(**base)


class TrainingPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = load("server")

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="forge-plan-test-"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def dataset(self, name, rows):
        folder = self.root / name
        folder.mkdir()
        (folder / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return folder

    def test_cpt_split_happens_before_chunking(self):
        # Regression: chunks of one document used to land on both sides of the split.
        # Every word carries its document id, so any chunk reveals which document it came from.
        import re as _re
        import cpt_data
        docs = [{"text": " ".join("d%02dw%03d" % (i, j) for j in range(400))} for i in range(12)]
        folder = self.dataset("cpt", docs)
        plan = self.server.plan_training_data(_body(training_mode="cpt", validation_fraction=0.25, max_seq_length=256), [folder], False)
        # CPT with a split now streams its chunks at run time instead of returning them in the plan.
        self.assertTrue(plan.get("stream_cpt_split"))
        self.assertIsNone(plan["train"])
        train_path, valid_path = self.root / "train.txt", self.root / "valid.txt"
        cpt_data.write_cpt_split_streams(
            [folder / "train.jsonl"], train_path, valid_path,
            lambda row, _index: row["text"], plan["cpt_context_limit"],
            plan["cpt_split"]["fraction"], plan["cpt_split"]["seed"],
        )

        def doc_ids(path):
            return set(_re.findall(r"d(\d\d)w", path.read_text(encoding="utf-8")))

        train_docs, valid_docs = doc_ids(train_path), doc_ids(valid_path)
        self.assertTrue(train_docs and valid_docs)
        self.assertEqual(train_docs & valid_docs, set())
        self.assertEqual(len(train_docs) + len(valid_docs), 12)

    def test_sft_split_counts_and_seed_reproducibility(self):
        rows = [{"messages": [{"role": "user", "content": "q%d" % i}, {"role": "assistant", "content": "a"}]} for i in range(20)]
        folder = self.dataset("sft", rows)
        a = self.server.plan_training_data(_body(validation_fraction=0.2, seed=3), [folder], False)
        b = self.server.plan_training_data(_body(validation_fraction=0.2, seed=3), [folder], False)
        self.assertEqual(len(a["valid"]), 4)
        self.assertEqual(len(a["train"]), 16)
        self.assertEqual(a["valid"], b["valid"])

    def test_plain_sft_only_counts_without_copying(self):
        rows = [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}] * 3
        folder = self.dataset("plain", rows)
        (folder / "dataset.json").write_text(json.dumps({"examples": 3}), encoding="utf-8")
        plan = self.server.plan_training_data(_body(), [folder], False)
        self.assertIsNone(plan["train"])
        self.assertEqual(plan["train_count"], 3)

    def test_too_small_split_is_rejected(self):
        folder = self.dataset("tiny", [{"text": "a"}, {"text": "b"}])
        with self.assertRaises(ValueError):
            self.server.plan_training_data(_body(validation_fraction=0.5), [folder], False)

    def test_vision_collision_across_split_gets_distinct_files(self):
        # Two different pictures named cat.jpg, one in train and one in valid. Shared state keeps both.
        folder = self.root / "vision"
        (folder / "images" / "a").mkdir(parents=True)
        (folder / "images" / "b").mkdir(parents=True)
        (folder / "images" / "a" / "cat.jpg").write_bytes(b"picture-A")
        (folder / "images" / "b" / "cat.jpg").write_bytes(b"picture-B")
        train_row = {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}], "images": ["images/a/cat.jpg"]}
        valid_row = {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "z"}], "images": ["images/b/cat.jpg"]}
        out = self.root / "run-data"
        out.mkdir()
        state = {"resolved": {}, "used_names": set()}
        self.server.prepare_vision_data_pairs([(train_row, folder)], out, "train.jsonl", state)
        self.server.prepare_vision_data_pairs([(valid_row, folder)], out, "valid.jsonl", state)
        contents = sorted(p.read_bytes() for p in (out / "images").iterdir())
        self.assertEqual(contents, [b"picture-A", b"picture-B"])

    def test_vision_plan_pairs_rows_with_their_dataset(self):
        folder = self.root / "v2"
        folder.mkdir()
        row = {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}], "images": ["images/cat.jpg"]}
        (folder / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        plan = self.server.plan_training_data(_body(), [folder], True)
        self.assertEqual(plan["train"][0][1], folder)


class TrainEndpointTests(unittest.TestCase):
    """POST /api/train through the real FastAPI app, with the Mac and the worker stubbed out."""

    @classmethod
    def setUpClass(cls):
        cls.server = load("server")
        from fastapi.testclient import TestClient
        cls.client = TestClient(cls.server.app)

    def setUp(self):
        self.runs_before = {p.name for p in self.server.RUNS.iterdir()} if self.server.RUNS.exists() else set()
        self.patches = [
            mock.patch.object(self.server, "cached_metal_status", lambda: (True, "ready")),
            mock.patch.object(self.server, "start_job", lambda *a, **k: None),
            mock.patch.object(self.server.importlib.util, "find_spec", lambda name: object()),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        for path in self.server.RUNS.iterdir():
            if path.name not in self.runs_before:
                shutil.rmtree(path, ignore_errors=True)

    def upload(self, content, name="data.jsonl"):
        resp = self.client.post("/api/datasets", files={"file": (name, content.encode("utf-8"), "application/jsonl")})
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()["id"]

    def chat_content(self, n=12):
        return "\n".join(json.dumps({"messages": [{"role": "user", "content": "q%d" % i}, {"role": "assistant", "content": "a%d" % i}]}) for i in range(n))

    def test_sft_run_is_created_with_example_counts(self):
        dataset_id = self.upload(self.chat_content(12))
        resp = self.client.post("/api/train", json={"model": "mlx-community/x", "dataset_id": dataset_id, "iterations": 5, "validation_fraction": 0.25, "seed": 1})
        self.assertEqual(resp.status_code, 200, resp.text)
        record = json.loads((self.server.RUNS / resp.json()["id"] / "run.json").read_text(encoding="utf-8"))
        self.assertEqual((record["train_examples"], record["valid_examples"]), (9, 3))

    def test_rejected_cpt_run_leaves_no_run_folder(self):
        # Chat rows are now accepted for CPT (converted to text), so use a
        # still-rejected CPT configuration — remote compute, which is SFT-only.
        dataset_id = self.upload(self.chat_content(3))
        before = {p.name for p in self.server.RUNS.iterdir()}
        resp = self.client.post("/api/train", json={"model": "mlx-community/x", "dataset_id": dataset_id, "training_mode": "cpt", "compute_target": "ssh_cuda", "iterations": 5})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual({p.name for p in self.server.RUNS.iterdir()}, before)

    def test_cpt_chat_run_converts_rows_to_text(self):
        dataset_id = self.upload(self.chat_content(12))
        resp = self.client.post("/api/train", json={"model": "mlx-community/x", "dataset_id": dataset_id, "training_mode": "cpt", "iterations": 5})
        self.assertEqual(resp.status_code, 200, resp.text)
        run_dir = self.server.RUNS / resp.json()["id"]
        rows = [json.loads(line) for line in (run_dir / "data" / "train.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(set(row) == {"text"} for row in rows))
        self.assertTrue(all("User: q" in row["text"] and "Assistant: a" in row["text"] for row in rows))


class RunRestartTests(unittest.TestCase):
    def test_update_restarts_the_app_the_launcher_starts(self):
        server = load("server")
        with mock.patch("os.execv") as execv:
            server._restart_after_update()
        args = execv.call_args[0][1]
        self.assertIn("forge_app:app", args)
        self.assertNotIn("server:app", args)


class AdapterFormatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = load("server")

    def setUp(self):
        self.adapter = self.server.RUNS / ("test-adapter-" + uuid.uuid4().hex[:8]) / "adapters"
        self.adapter.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.adapter.parent, ignore_errors=True)

    def test_mlx_adapter_checks(self):
        (self.adapter / "adapters.safetensors").write_bytes(b"x")
        self.assertEqual(self.server._local_adapter(str(self.adapter), "mlx"), self.adapter.resolve())
        with self.assertRaises(self.server.HTTPException) as ctx:
            self.server._local_adapter(str(self.adapter), "transformers")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_peft_adapter_checks(self):
        (self.adapter / "adapter_model.safetensors").write_bytes(b"x")
        self.assertIsNotNone(self.server._local_adapter(str(self.adapter), "transformers"))
        with self.assertRaises(self.server.HTTPException):
            self.server._local_adapter(str(self.adapter), "mlx")

    def test_adapter_must_live_under_runs(self):
        with self.assertRaises(self.server.HTTPException):
            self.server._local_adapter("/etc", "mlx")


class ExportGuardTests(unittest.TestCase):
    """Fusing is permanent, so export must refuse adapters that cannot be fused."""

    @classmethod
    def setUpClass(cls):
        cls.server = load("server")
        from fastapi.testclient import TestClient
        cls.client = TestClient(cls.server.app)

    def setUp(self):
        self.run_id = "test-export-" + uuid.uuid4().hex[:8]
        self.run_dir = self.server.RUNS / self.run_id
        (self.run_dir / "adapters").mkdir(parents=True)
        (self.run_dir / "adapters" / "adapters.safetensors").write_bytes(b"x")
        self.patches = [
            mock.patch.object(self.server, "cached_metal_status", lambda: (True, "ready")),
            mock.patch.object(self.server, "start_job", lambda *a, **k: None),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        shutil.rmtree(self.run_dir, ignore_errors=True)

    def write_run(self, **fields):
        (self.run_dir / "run.json").write_text(json.dumps({"id": self.run_id, **fields}), encoding="utf-8")

    def export(self, model="mlx-community/base"):
        return self.client.post("/api/export", json={"model": model, "adapter_path": str(self.run_dir / "adapters"), "format": "mlx", "output_name": "t"})

    def test_remote_run_cannot_be_fused(self):
        self.write_run(model="mlx-community/base", compute_target="ssh_cuda")
        resp = self.export()
        self.assertEqual(resp.status_code, 400)
        self.assertIn("remote CUDA", resp.json()["detail"])

    def test_base_model_mismatch_is_rejected(self):
        self.write_run(model="mlx-community/base", compute_target="local")
        resp = self.export(model="someone/else")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("trained on", resp.json()["detail"])

    def test_matching_local_run_is_accepted(self):
        self.write_run(model="mlx-community/base", compute_target="local")
        self.assertEqual(self.export().status_code, 200)

    def test_ternary_export_queues_experimental_pipeline(self):
        self.write_run(model="mlx-community/base", compute_target="local")
        captured = {}

        def capture_start(job_id, command, env=None):
            captured.update(job_id=job_id, command=command)

        with mock.patch.object(self.server.deps, "check", return_value={"ready": True, "missing": []}), \
             mock.patch.object(self.server, "start_job", side_effect=capture_start):
            response = self.client.post("/api/export", json={
                "model": "mlx-community/base",
                "adapter_path": str(self.run_dir / "adapters"),
                "format": "ternary",
                "output_name": "ternary-test",
                "ternary_group_size": 128,
                "ternary_threshold": 0.7,
                "ternary_preserve_embeddings": True,
                "ternary_preserve_vision": True,
            })

        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("ternary_export.py", captured["command"][1])
        self.assertIn("--group-size", captured["command"])
        self.assertIn("128", captured["command"])
        self.assertIn("--preserve-embeddings", captured["command"])
        self.assertNotIn("--quantize-vision", captured["command"])
        job = self.server.JOBS[captured["job_id"]]
        self.assertEqual(job["format"], "ternary")
        self.assertEqual(job["ternary_group_size"], 128)

    def test_ternary_export_rejects_unsupported_group_size(self):
        self.write_run(model="mlx-community/base", compute_target="local")
        response = self.client.post("/api/export", json={
            "model": "mlx-community/base",
            "adapter_path": str(self.run_dir / "adapters"),
            "format": "ternary",
            "ternary_group_size": 100,
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn("group size", response.json()["detail"])


    def test_base_model_export_queues_direct_conversion_without_adapter(self):
        source = Path(tempfile.mkdtemp(prefix="forge-base-source-"))
        (source / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
        old_models, old_exports = self.server.MODELS, self.server.EXPORTS
        temp_root = Path(tempfile.mkdtemp(prefix="forge-direct-export-"))
        self.server.MODELS = temp_root / "models"
        self.server.EXPORTS = temp_root / "exports"
        captured = {}
        try:
            with mock.patch.object(self.server.deps, "check", return_value={"ready": True, "missing": []}), \
                 mock.patch.object(self.server, "_resolve_cached_model_path", return_value=source), \
                 mock.patch.object(self.server, "start_job", side_effect=lambda job_id, command, env=None: captured.update(job_id=job_id, command=command)):
                response = self.client.post("/api/export", json={
                    "model": "org/pretrained-model",
                    "source_type": "base_model",
                    "format": "ternary",
                    "output_name": "direct-model",
                })
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIn("direct_export.py", captured["command"][1])
            self.assertEqual(captured["command"][captured["command"].index("--format") + 1], "ternary")
            self.assertEqual(captured["command"][captured["command"].index("--model") + 1], str(source))
            self.assertNotIn("--adapter-path", captured["command"])
            self.assertEqual(self.server.JOBS[captured["job_id"]]["source_type"], "base_model")
        finally:
            if captured.get("job_id"):
                self.server.JOBS.pop(captured["job_id"], None)
            self.server.MODELS, self.server.EXPORTS = old_models, old_exports
            shutil.rmtree(source, ignore_errors=True)
            shutil.rmtree(temp_root, ignore_errors=True)

    def test_base_model_export_waits_for_hub_download_then_converts(self):
        model_id = "org/not-yet-cached-model"
        self.server.DOWNLOADS.pop(model_id, None)
        # Patch the job-thread helper rather than threading.Thread, which is process-global.
        with mock.patch.object(self.server.deps, "check", return_value={"ready": True, "missing": []}), \
             mock.patch.object(self.server, "_resolve_cached_model_path", return_value=None), \
             mock.patch.object(self.server, "start_model_download", return_value={"model": model_id, "status": "downloading"}), \
             mock.patch.object(self.server, "_start_job_thread") as start_thread:
            response = self.client.post("/api/export", json={
                "model": model_id,
                "source_type": "base_model",
                "format": "mlx",
                "output_name": "auto-download-convert",
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["download_started"])
        call = start_thread.call_args
        self.assertEqual(call.args[1], self.server._watch_export_download)
        watcher_args = call.args[3]
        self.assertEqual(watcher_args[1], model_id)
        self.assertIn("direct_export.py", watcher_args[2][1])
        export_id = response.json()["id"]
        self.server.JOBS.pop(export_id, None)
        self.server.DOWNLOADS.pop(model_id, None)
        shutil.rmtree(self.server.EXPORTS / export_id, ignore_errors=True)


class CompareEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = load("server")
        from fastapi.testclient import TestClient
        cls.client = TestClient(cls.server.app)

    def make_eval(self, eval_id, benchmark, max_samples, rows):
        folder = self.server.EVALUATIONS / eval_id
        folder.mkdir(parents=True)
        record = {"id": eval_id, "benchmark": benchmark, "max_samples": max_samples, "model": "m", "runtime": "mlx", "score": 0, "correct": 0, "total": len(rows)}
        (folder / "evaluation.json").write_text(json.dumps(record), encoding="utf-8")
        (folder / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return eval_id

    def setUp(self):
        self.ids = []

    def tearDown(self):
        for eval_id in self.ids:
            shutil.rmtree(self.server.EVALUATIONS / eval_id, ignore_errors=True)

    def test_paired_comparison_over_http(self):
        base_id = "test-base-" + uuid.uuid4().hex[:6]
        tuned_id = "test-tuned-" + uuid.uuid4().hex[:6]
        self.ids += [base_id, tuned_id]
        base_rows = [{"index": i, "expected": "A", "correct": i < 4} for i in range(10)]
        tuned_rows = [{"index": i, "expected": "A", "correct": i < 9} for i in range(10)]
        self.make_eval(base_id, "arc_challenge", 10, base_rows)
        self.make_eval(tuned_id, "arc_challenge", 10, tuned_rows)
        resp = self.client.get("/api/evaluations/compare", params={"a": tuned_id, "b": base_id})
        self.assertEqual(resp.status_code, 200, resp.text)
        comparison = resp.json()["comparison"]
        self.assertEqual(comparison["paired_examples"], 10)
        self.assertEqual(comparison["a_only_correct"], 5)
        self.assertEqual(comparison["b_only_correct"], 0)
        self.assertGreater(comparison["difference_points"], 0)

    def test_different_benchmarks_are_rejected(self):
        a, b = "test-a-" + uuid.uuid4().hex[:6], "test-b-" + uuid.uuid4().hex[:6]
        self.ids += [a, b]
        self.make_eval(a, "arc_challenge", 5, [{"index": 0, "expected": "A", "correct": True}])
        self.make_eval(b, "mmlu", 5, [{"index": 0, "expected": "A", "correct": True}])
        self.assertEqual(self.client.get("/api/evaluations/compare", params={"a": a, "b": b}).status_code, 400)

    def test_missing_predictions_explain_how_to_fix(self):
        eval_id = "test-old-" + uuid.uuid4().hex[:6]
        self.ids.append(eval_id)
        folder = self.server.EVALUATIONS / eval_id
        folder.mkdir(parents=True)
        (folder / "evaluation.json").write_text(json.dumps({"id": eval_id, "benchmark": "arc_challenge", "max_samples": 5}), encoding="utf-8")
        resp = self.client.get("/api/evaluations/compare", params={"a": eval_id, "b": eval_id})
        self.assertEqual(resp.status_code, 404)
        self.assertIn("Run it again", resp.json()["detail"])


# ---------------------------------------------------------------------------
# Remote CUDA worker helpers (pure Python, no torch needed)
# ---------------------------------------------------------------------------

class FakeTokenizer:
    eos_token = "<eos>"
    pad_token = None
    pad_token_id = 0
    eos_token_id = 2
    chat_template = None

    def __init__(self):
        self.calls = []

    def __call__(self, text, add_special_tokens=True, truncation=False, max_length=None):
        self.calls.append((text, add_special_tokens))
        ids = [3 + (ord(c) % 40) for c in text]
        if add_special_tokens:
            ids = [1] + ids
        if truncation and max_length:
            ids = ids[:max_length]
        return {"input_ids": ids}

    def apply_chat_template(self, messages, tokenize=False):
        return "<BOS>" + "".join("<" + m["role"] + ">" + m["content"] for m in messages)


class RemoteWorkerHelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worker = load("remote_train")

    def test_text_rows_get_an_end_of_sequence_string(self):
        tok = FakeTokenizer()
        self.worker.encode_text_row(tok, {"text": "hello"}, 100)
        self.assertEqual(tok.calls[-1][0], "hello<eos>")
        self.worker.encode_text_row(tok, {"prompt": "Q:", "completion": "A"}, 100)
        self.assertEqual(tok.calls[-1][0], "Q:A<eos>")

    def test_chat_rows_do_not_add_special_tokens_twice(self):
        tok = FakeTokenizer()
        self.worker.encode_text_row(tok, {"messages": [{"role": "user", "content": "x"}]}, 100)
        self.assertFalse(tok.calls[-1][1], "the chat template already writes BOS; add_special_tokens must be off")

    def test_padding_masks_only_padding(self):
        input_ids, attention, labels = self.worker.pad_batch([[5, 6, 2], [7, 2]], pad_id=0)
        self.assertEqual(input_ids, [[5, 6, 2], [7, 2, 0]])
        self.assertEqual(attention, [[1, 1, 1], [1, 1, 0]])
        self.assertEqual(labels, [[5, 6, 2], [7, 2, -100]])
        self.assertEqual(labels[0][2], 2, "the real end-of-sequence token must keep its loss")

    def test_argument_defaults(self):
        args = self.worker.parse_args(["--model", "m", "--data", "d", "--output-dir", "o", "--iters", "3",
                                       "--learning-rate", "0.001", "--batch-size", "1"])
        self.assertEqual((args.lora_rank, args.lora_alpha, args.max_seq_length), (16, 32, 2048))

    def test_empty_training_file_is_a_clear_error(self):
        path = Path(tempfile.mkdtemp()) / "empty.jsonl"
        path.write_text("\n", encoding="utf-8")
        try:
            with self.assertRaises(SystemExit):
                self.worker.read_rows(str(path))
        finally:
            shutil.rmtree(path.parent, ignore_errors=True)


# ---------------------------------------------------------------------------
# Small fixes: profile permissions, shared thinking split, image temp files
# ---------------------------------------------------------------------------

class SmallFixTests(unittest.TestCase):
    def test_profile_is_owner_only(self):
        setup_profile = load("setup_profile")
        folder = Path(tempfile.mkdtemp())
        try:
            path = folder / "profile.json"
            setup_profile.save_profile({"runtime": "mlx", "display_name": "Ada"}, None, path)
            mode = stat.S_IMODE(os.stat(path).st_mode)
            self.assertEqual(mode, 0o600)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_avatar_rejects_non_numeric_content_length(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        setup_avatar = load("setup_avatar")
        app = FastAPI(telemetry={"logs": False})
        app.include_router(setup_avatar.router)
        client = TestClient(app)
        resp = client.post("/api/profile/avatar", content=b"x", headers={"content-length": "abc"})
        self.assertEqual(resp.status_code, 400)

    def test_thinking_split_is_shared_between_engines_and_server(self):
        import importlib
        engines = importlib.import_module("engines")  # the same module object server.py imports
        server = load("server")
        self.assertIs(server.split_thinking, engines.split_thinking)
        self.assertEqual(engines.split_thinking("<think>plan</think>Answer"), ("plan", "Answer"))

    def test_data_url_image_is_temporary_and_path_is_not(self):
        vision = load("vision_local")
        path, temporary = vision.save_chat_image("data:image/png;base64,iVBORw0KGgo=")
        try:
            self.assertTrue(temporary)
            self.assertTrue(path.exists())
        finally:
            vision._discard(path, temporary)
        self.assertFalse(path.exists())
        local, temporary = vision.save_chat_image("/tmp/does-not-matter.png")
        self.assertFalse(temporary)
        self.assertEqual(local, Path("/tmp/does-not-matter.png"))

    def test_engine_vision_check_uses_peft_weights(self):
        engines = load("engines")
        folder = Path(tempfile.mkdtemp())
        try:
            self.assertFalse(engines.has_peft_weights(str(folder)))
            (folder / "adapter_model.safetensors").write_bytes(b"x")
            self.assertTrue(engines.has_peft_weights(str(folder)))
        finally:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Run a small, reproducible slice of public language-model benchmarks.

Input: one JSON request on stdin (see server.py EvaluationRequest).
Output: per-item predictions in predictions.jsonl, a summary in the
evaluation record, and one FORGE_RESULT line for the server to parse.

Reproducibility: examples are shuffled with a fixed seed (42), so two runs
with the same benchmark and sample count score the same items. Decoding is
greedy, prompts are versioned (bench_scoring.PROMPT_VERSION), and every
result records its settings. Two runs can be compared item by item with
bench_scoring.compare_predictions.
"""
from __future__ import annotations
import ast
import json
import platform
import re
import tempfile
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_scoring import (  # noqa: E402
    LETTERS, PROMPT_VERSION, Example, numbers_equal, normalize_text, parse_choice, parse_number,
    prepare_example, relaxed_numeric_equal, text_answers_equal, visible_answer, wilson_interval,
)
from engines import remote_engine, transformers_generate, transformers_vision_generate  # noqa: E402
from reasoning import format_chat_prompt  # noqa: E402

SHUFFLE_SEED = 42
MAX_CONSECUTIVE_ERRORS = 5
UNPARSED_WARNING_RATE = 0.10
DEFAULT_MAX_NEW_TOKENS = {"choice": 256, "number": 768, "text": 512}
SCORER_NAME = "bench_scoring v" + PROMPT_VERSION

BENCHMARKS = {
    "gdpval": {
        "name": "OpenAI GDPval",
        "dataset": "openai/gdpval",
        "split": "public",
        "metric": "Expert/human work-product comparison",
        "runner": "gdpval",
        "category": "work_products",
        "max_samples": 220,
        "public_subset": True,
        "public_task_count": 220,
        "full_research_task_count": 1320,
    },
    "swebench_lite": {
        "name": "SWE-bench Lite", "dataset": "princeton-nlp/SWE-bench_Lite",
        "split": "test", "metric": "Resolved issues (%)", "runner": "swebench", "category": "coding",
        "max_samples": 300,
    },
    "swebench_verified": {
        "name": "SWE-bench Verified", "dataset": "princeton-nlp/SWE-bench_Verified",
        "split": "test", "metric": "Resolved issues (%)", "runner": "swebench", "category": "coding",
        "max_samples": 500,
    },
    "swebench_full": {
        "name": "SWE-bench Full", "dataset": "princeton-nlp/SWE-bench",
        "split": "test", "metric": "Resolved issues (%)", "runner": "swebench", "category": "coding",
        "max_samples": 2294,
    },
    "humaneval": {
        "name": "HumanEval", "dataset": "openai/openai_humaneval · openai_humaneval",
        "split": "test", "metric": "pass@1", "runner": "code", "category": "coding",
        "max_samples": 164,
    },
    "mbpp": {
        "name": "MBPP", "dataset": "google-research-datasets/mbpp · sanitized",
        "split": "test", "metric": "pass@1", "runner": "code", "category": "coding",
        "max_samples": 500,
    },
    "bigcodebench": {
        "name": "BigCodeBench", "dataset": "bigcode/bigcodebench · v0.1.4",
        "split": "v0.1.4", "metric": "pass@1 · supported standard-library subset",
        "runner": "code", "category": "coding", "max_samples": 1140,
    },
    "livecodebench": {
        "name": "LiveCodeBench", "dataset": "bzantium/livecodebench · v6 incremental slice (official schema mirror)",
        "split": "v6", "metric": "pass@1 · Forge Python stdin/stdout subset",
        "runner": "code", "category": "coding", "max_samples": 175,
    },
    "chartqa": {
        "name": "ChartQA", "dataset": "HuggingFaceM4/ChartQA",
        "split": "test", "metric": "Relaxed accuracy (±5% numeric)", "answer_type": "text",
        "category": "vision", "max_samples": 2500,
    },
    "boolq": {
        "name": "BoolQ", "dataset": "google/boolq",
        "split": "validation", "metric": "Accuracy", "answer_type": "choice",
        "category": "reading_comprehension", "max_samples": 3270,
    },
    "piqa": {
        "name": "PIQA", "dataset": "ybisk/piqa",
        "split": "validation", "metric": "Two-choice accuracy", "answer_type": "choice",
        "category": "commonsense", "max_samples": 1838,
    },
    "openbookqa": {
        "name": "OpenBookQA", "dataset": "allenai/openbookqa · main",
        "split": "test", "metric": "Four-choice accuracy", "answer_type": "choice",
        "category": "science", "max_samples": 500,
    },
    "bbh_logical_deduction": {
        "name": "BBH · Logical Deduction", "dataset": "lukaemon/bbh · logical_deduction_five_objects",
        "split": "test", "metric": "Exact normalized match", "answer_type": "text",
        "category": "reasoning", "max_samples": 250,
    },
    "bbh_temporal_sequences": {
        "name": "BBH · Temporal Sequences", "dataset": "lukaemon/bbh · temporal_sequences",
        "split": "test", "metric": "Exact normalized match", "answer_type": "text",
        "category": "reasoning", "max_samples": 250,
    },
    "bbh_word_sorting": {
        "name": "BBH · Word Sorting", "dataset": "lukaemon/bbh · word_sorting",
        "split": "test", "metric": "Exact normalized match", "answer_type": "text",
        "category": "reasoning", "max_samples": 250,
    },
    "arc_challenge": {
        "name": "ARC-Challenge",
        "dataset": "allenai/ai2_arc · ARC-Challenge",
        "split": "test",
        "metric": "Multiple-choice accuracy",
        "answer_type": "choice",
    },
    "hellaswag": {
        "name": "HellaSwag",
        "dataset": "Rowan/hellaswag",
        "split": "validation",
        "metric": "Multiple-choice accuracy",
        "answer_type": "choice",
    },
    "gsm8k": {
        "name": "GSM8K",
        "dataset": "openai/gsm8k · main",
        "split": "test",
        "metric": "Exact final-answer accuracy",
        "answer_type": "number",
    },
    "mmlu": {
        "name": "MMLU",
        "dataset": "cais/mmlu · all",
        "split": "test",
        "metric": "Multiple-choice accuracy",
        "answer_type": "choice",
    },
    "gpqa_diamond": {
        "name": "GPQA Diamond",
        "dataset": "Idavidrein/gpqa · gpqa_diamond",
        "split": "train",
        "metric": "Multiple-choice accuracy",
        "answer_type": "choice",
    },


    "mmlu_pro": {
        "name": "MMLU-Pro",
        "dataset": "TIGER-Lab/MMLU-Pro",
        "split": "test",
        "metric": "Multiple-choice accuracy",
        "answer_type": "choice",
    },
    "arc_easy": {
        "name": "ARC-Easy",
        "dataset": "allenai/ai2_arc · ARC-Easy",
        "split": "test",
        "metric": "Multiple-choice accuracy",
        "answer_type": "choice",
    },
    "winogrande": {
        "name": "Winogrande",
        "dataset": "allenai/winogrande · winogrande_xl",
        "split": "validation",
        "metric": "Multiple-choice accuracy",
        "answer_type": "choice",
    },
    "truthfulqa_mc1": {
        "name": "TruthfulQA (MC1)",
        "dataset": "truthfulqa/truthful_qa · multiple_choice",
        "split": "validation",
        "metric": "Multiple-choice accuracy",
        "answer_type": "choice",
    },
}

# Public benchmark keys, in registry order. The server imports this to validate requests.
for _benchmark_id, _category in {
    "arc_challenge": "reasoning", "hellaswag": "commonsense", "gsm8k": "math",
    "mmlu": "knowledge", "mmlu_pro": "knowledge", "arc_easy": "science",
    "winogrande": "commonsense", "truthfulqa_mc1": "truthfulness",
    "gpqa_diamond": "expert_reasoning", "piqa": "commonsense", "openbookqa": "science",
}.items():
    BENCHMARKS[_benchmark_id].setdefault("category", _category)


SUPPORTED_BENCHMARKS = tuple(BENCHMARKS)


CODING_SAFE_IMPORTS = frozenset({
    "math", "typing", "collections", "itertools", "functools", "heapq",
    "bisect", "operator", "string", "re", "statistics", "fractions",
    "decimal", "cmath",
})
CODING_BLOCKED_NAMES = frozenset({
    "eval", "exec", "compile", "open", "input", "breakpoint", "globals",
    "locals", "vars", "getattr", "setattr", "delattr", "help", "dir",
})


class _ConsecutiveErrorGuard:
    """Stops a run after MAX_CONSECUTIVE_ERRORS generation failures in a row. Pass None to reset."""

    def __init__(self) -> None:
        self.run = 0
        self.first = None

    def record(self, error) -> None:
        if error is None:
            self.run = 0
            return
        self.first = self.first or str(error)
        self.run += 1
        if self.run >= MAX_CONSECUTIVE_ERRORS:
            raise RuntimeError("Stopped after " + str(MAX_CONSECUTIVE_ERRORS) + " failed requests in a row. First error: " + str(self.first))


def load_examples(benchmark: str, limit: int) -> list[dict]:
    """Return a seeded, reproducible sample of benchmark rows, in a fixed order."""
    from datasets import load_dataset
    if benchmark == "humaneval":
        raise ValueError("This benchmark uses a specialized runner, not the question-answering loader.")
    if benchmark == "mmlu":
        rows = load_dataset("cais/mmlu", "all", split="test")
    elif benchmark == "gpqa_diamond":
        rows = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    elif benchmark == "arc_challenge":
        rows = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    elif benchmark == "arc_easy":
        rows = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    elif benchmark == "hellaswag":
        rows = load_dataset("Rowan/hellaswag", split="validation")
    elif benchmark == "gsm8k":
        rows = load_dataset("openai/gsm8k", "main", split="test")
    elif benchmark == "mmlu_pro":
        rows = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    elif benchmark == "winogrande":
        rows = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    elif benchmark == "truthfulqa_mc1":
        rows = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
        # Rows with more options than LETTERS can hold are dropped before sampling, because
        # they cannot be lettered A..J. Dropping them keeps the sample deterministic.
        rows = rows.filter(lambda row: len(row["mc1_targets"]["choices"]) <= len(LETTERS))
    elif benchmark == "boolq":
        rows = load_dataset("google/boolq", split="validation")
    elif benchmark == "piqa":
        rows = load_dataset("ybisk/piqa", split="validation")
    elif benchmark == "openbookqa":
        rows = load_dataset("allenai/openbookqa", "main", split="test")
    elif benchmark.startswith("bbh_"):
        config = {
            "bbh_logical_deduction": "logical_deduction_five_objects",
        }.get(benchmark, benchmark.removeprefix("bbh_"))
        rows = load_dataset("lukaemon/bbh", config, split="test")
    elif benchmark == "chartqa":
        rows = load_dataset("HuggingFaceM4/ChartQA", split="test")
    else:
        raise ValueError("Unknown public benchmark: " + benchmark)
    shuffled = rows.shuffle(seed=SHUFFLE_SEED)
    selected = shuffled.select(range(min(limit, len(shuffled))))
    return [dict(row) for row in selected]


def score_output(example: Example, output: str) -> dict:
    """Parse one model response and grade it. Returns predicted answer, correctness, and parse method."""
    if example.answer_type == "choice":
        parsed = parse_choice(output, example.valid_letters)
        return {"predicted": parsed.letter, "correct": parsed.letter == example.gold, "parse": parsed.method}
    if example.answer_type == "text":
        _, truncated = visible_answer(output)
        predicted = normalize_text(output)
        number = parse_number(output).value
        accepted = example.extra.get("accepted_answers") or [example.gold]
        correct = any(
            text_answers_equal(predicted, str(answer))
            or (example.extra.get("relaxed_numeric") and relaxed_numeric_equal(number, str(answer)))
            for answer in accepted
        )
        return {
            "predicted": predicted,
            "correct": correct,
            "parse": "truncated" if truncated else ("unparsed" if not predicted else "exact_text"),
        }
    parsed = parse_number(output)
    return {"predicted": parsed.value, "correct": numbers_equal(parsed.value, example.gold), "parse": parsed.method}


def _library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ("datasets", "mlx_lm", "transformers"):
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:
            continue
    return versions


def _materialize_dataset_image(image: Any) -> Path:
    """Save a decoded Hugging Face image feature to a temporary local PNG."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if path.is_file():
            return path
        raise ValueError("ChartQA image path does not exist.")
    if isinstance(image, dict):
        path = image.get("path")
        if path and Path(path).is_file():
            return Path(path)
        image = image.get("bytes")
    suffix = ".png"
    with tempfile.NamedTemporaryFile(prefix="forge-chartqa-", suffix=suffix, delete=False) as handle:
        target = Path(handle.name)
    try:
        if isinstance(image, (bytes, bytearray)):
            target.write_bytes(bytes(image))
        elif hasattr(image, "save"):
            image.save(target, format="PNG")
        else:
            raise ValueError("ChartQA returned an unsupported image value.")
        return target
    except Exception:
        target.unlink(missing_ok=True)
        raise


def run_qa_benchmark(request: dict, folder: Path, generate) -> dict:
    """Score a multiple-choice or numeric benchmark, item by item.

    A failed generation request is recorded and excluded from the score (coverage_rate
    reports how many items were gradeable). A response that is graded wrong, unparsed or
    truncated counts as wrong. MAX_CONSECUTIVE_ERRORS failures in a row stop the run.
    """
    benchmark = request["benchmark"]
    info = BENCHMARKS[benchmark]
    answer_type = info["answer_type"]
    limit = int(request["max_samples"])
    max_new = int(request.get("max_new_tokens") or DEFAULT_MAX_NEW_TOKENS[answer_type])
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    started = time.monotonic()
    items = load_examples(benchmark, limit)
    total = len(items)
    if total == 0:
        raise RuntimeError("The selected dataset split returned zero examples; no score was produced.")
    correct = errors = unparsed = truncated = consecutive = 0
    parsed = empty_outputs = 0
    latencies: list[float] = []
    subjects: dict[str, dict[str, int]] = {}
    first_error = None
    predictions_path = folder / request.get("predictions_file", "predictions.jsonl")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w", encoding="utf-8") as sink:
        for position, row in enumerate(items):
            done = position + 1
            example = prepare_example(benchmark, row)
            item_started = time.monotonic()
            error = None
            output = ""
            image_path = None
            try:
                messages = [{"role": "user", "content": example.prompt}]
                image_value = example.extra.get("image")
                if image_value is not None:
                    image_path = _materialize_dataset_image(image_value)
                    output = str(generate(messages, max_new, image=str(image_path)) or "")
                else:
                    output = str(generate(messages, max_new) or "")
                consecutive = 0
            except Exception as exc:  # recorded per item; see MAX_CONSECUTIVE_ERRORS
                error = str(exc)[:500] or exc.__class__.__name__
                first_error = first_error or error
                consecutive += 1
            finally:
                if image_path is not None and image_path.name.startswith("forge-chartqa-"):
                    image_path.unlink(missing_ok=True)
            latency_ms = round((time.monotonic() - item_started) * 1000)
            if error is None:
                graded = score_output(example, output)
                latencies.append(latency_ms)
            else:
                graded = {"predicted": "", "correct": False, "parse": "error"}
                errors += 1
            if graded["correct"]:
                correct += 1
            if graded["parse"] == "unparsed":
                unparsed += 1
            if graded["parse"] == "truncated":
                truncated += 1
            if graded["parse"] not in {"unparsed", "truncated", "error"}:
                parsed += 1
            if not output.strip():
                empty_outputs += 1
            if example.subject is not None and error is None:
                bucket = subjects.setdefault(example.subject, {"correct": 0, "total": 0})
                bucket["total"] += 1
                bucket["correct"] += int(graded["correct"])
            record = {
                "index": position, "expected": example.gold, **graded,
                "latency_ms": latency_ms, "error": error, "output": output[:6000],
            }
            if example.subject is not None:
                record["subject"] = example.subject
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            if done % 10 == 0 or done == total:
                sink.flush()
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                raise RuntimeError("Stopped after " + str(MAX_CONSECUTIVE_ERRORS) + " failed requests in a row. First error: " + str(first_error))
            if done == 1 or done % 10 == 0 or done == total:
                print("Iter " + str(done) + "/" + str(total) + " · accuracy " + str(round(100 * correct / done, 2))
                      + "% · errors " + str(errors), flush=True)
    scored_total = total - errors
    lo, hi = wilson_interval(correct, scored_total) if scored_total else (None, None)
    warnings = []
    if total and unparsed / total > UNPARSED_WARNING_RATE:
        warnings.append("High unparsed rate (" + str(round(100 * unparsed / total)) + "%): the model did not state a clear answer. "
                        "Check the chat template, or raise max new tokens for reasoning models.")
    if truncated:
        warnings.append(str(truncated) + " response(s) ended inside a <think> block. Raise max new tokens so reasoning can finish.")
    if errors:
        warnings.append(str(errors) + " generation request(s) failed and were excluded from accuracy. " +
                        str(scored_total) + "/" + str(total) + " examples produced a gradeable response.")
    if empty_outputs:
        warnings.append(str(empty_outputs) + " model response(s) were empty. Check the selected model/runtime response path.")
    if total and parsed == 0:
        warnings.append("No answers could be parsed. This score may reflect an output-format or chat-template mismatch rather than model accuracy.")
    result = {
        "benchmark": benchmark, "name": info["name"], "category": info.get("category"), "reasoning_effort": request.get("reasoning_effort", "auto"),
        "dataset": info["dataset"], "split": info["split"],
        "metric": info["metric"], "score": round(100 * correct / scored_total, 2) if scored_total else None,
        "ci95_low": round(100 * lo, 2) if lo is not None else None,
        "ci95_high": round(100 * hi, 2) if hi is not None else None,
        "correct": correct, "total": total, "scored_total": scored_total, "errors": errors,
        "coverage_rate": round(100 * scored_total / total, 2) if total else 0.0,
        "unparsed": unparsed, "truncated": truncated,
        "parsed": parsed, "parse_rate": round(100 * parsed / scored_total, 2) if scored_total else 0.0,
        "empty_outputs": empty_outputs,
        "avg_latency_ms": round(sum(latencies) / len(latencies)) if latencies else None,
        "duration_seconds": round(time.monotonic() - started, 1),
        "requested_samples": limit, "seed": SHUFFLE_SEED, "decoding": "greedy", "max_new_tokens": max_new,
        "prompt_version": PROMPT_VERSION, "scorer": SCORER_NAME, "warnings": warnings,
        "runtime": request["runtime"], "model": request["model"], "adapter_path": request.get("adapter_path"),
        "predictions_file": predictions_path.name, "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "libraries": _library_versions(),
    }
    if subjects:
        result["by_subject"] = {
            name: {"correct": v["correct"], "total": v["total"], "score": round(100 * v["correct"] / v["total"], 2)}
            for name, v in sorted(subjects.items())
        }
    return result


def _human_eval_code(output: str, prompt: str) -> str:
    """Extract a Python completion, accepting either fenced or plain model output."""
    text = str(output or "").strip()
    match = re.search(r"```(?:python)?[ \t]*(?:\r?\n)?(.*?)```", text, re.IGNORECASE | re.DOTALL)
    if match:
        text = match.group(1)
    if text.startswith(prompt):
        text = text[len(prompt):]
    return text.strip("\n")


def _run_humaneval_test(row: dict, completion: str, timeout: int = 15) -> tuple[bool, str]:
    """Run generated code in a constrained, dependency-free Python subprocess.

    This is a lightweight local execution boundary, not a replacement for a
    VM/container against hostile code. Generated completions are AST-checked,
    restricted to a small builtins/import allowlist, and resource-limited.
    """
    allowed_imports = CODING_SAFE_IMPORTS
    blocked_names = CODING_BLOCKED_NAMES
    try:
        prompt_text = str(row["prompt"])
        prompt_lines = prompt_text.count("\n")
        # Parse prompt + completion together, so full-function answers and top-level imports are valid code.
        tree = ast.parse(prompt_text + (completion or "    pass"))
        for node in ast.walk(tree):
            if getattr(node, "lineno", prompt_lines + 1) <= prompt_lines:
                continue  # the dataset prompt is trusted; only the model's code is screened
            if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in blocked_names):
                return False, "Rejected unsafe identifier: " + node.id
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                return False, "Rejected private/dunder attribute access."
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] not in allowed_imports:
                        return False, "Import is not allowed in the local benchmark runner: " + alias.name
            if isinstance(node, ast.ImportFrom):
                if not node.module or node.module.split(".")[0] not in allowed_imports:
                    return False, "Import is not allowed in the local benchmark runner: " + str(node.module)
                if any(alias.name.startswith("_") for alias in node.names):
                    return False, "Private imports are not allowed."
    except SyntaxError as exc:
        return False, "Generated code has a syntax error: " + str(exc)

    source = (
        str(row["prompt"]) + completion + "\n\n" + str(row["test"])
        + "\ncheck(" + str(row["entry_point"]) + ")\n"
    )
    runner = r"""
import builtins, importlib, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (8, 9))
    resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except (ImportError, OSError, ValueError, AttributeError):
    pass
allowed = __ALLOWED__
def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in allowed:
        raise ImportError("Import blocked by Forge's local benchmark runner: " + name)
    return importlib.import_module(name)
names = (
    "abs all any bin bool bytearray bytes callable chr classmethod complex "
    "dict divmod enumerate filter float format frozenset int isinstance "
    "issubclass iter len list map max min next object oct ord pow property "
    "range repr reversed round set slice sorted staticmethod str sum super "
    "tuple zip __build_class__ BaseException Exception ArithmeticError "
    "AssertionError AttributeError IndexError KeyError LookupError "
    "NameError NotImplementedError OverflowError RuntimeError StopIteration "
    "TypeError ValueError ZeroDivisionError"
).split()
safe = {name: getattr(builtins, name) for name in names}
safe["__import__"] = safe_import
namespace = {"__builtins__": safe, "__name__": "__main__"}
code = sys.stdin.read()
exec(compile(code, "<humaneval>", "exec"), namespace, namespace)
"""
    runner = runner.replace("__ALLOWED__", repr(sorted(CODING_SAFE_IMPORTS)))
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", runner],
            input=source, text=True, capture_output=True, timeout=timeout,
            cwd=str(Path(__file__).resolve().parent),
        )
        detail = (result.stderr or result.stdout or "")[-1200:]
        return result.returncode == 0, detail
    except subprocess.TimeoutExpired:
        return False, "Execution timed out after " + str(timeout) + " seconds."
    except OSError as exc:
        return False, "Local Python execution failed: " + str(exc)


def run_humaneval_benchmark(request: dict, folder: Path, generate) -> dict:
    """Score HumanEval pass@1 with Forge's local constrained Python runner."""
    from datasets import load_dataset

    started = time.monotonic()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    rows = load_dataset("openai/openai_humaneval", "openai_humaneval", split="test")
    rows = rows.shuffle(seed=SHUFFLE_SEED)
    limit = min(int(request.get("max_samples", 100)), 164)
    examples = [dict(row) for row in rows.select(range(min(limit, len(rows))))]
    passed = errors = 0
    predictions_path = folder / request.get("predictions_file", "predictions/humaneval.jsonl")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    max_new = int(request.get("max_new_tokens") or 1024)
    guard = _ConsecutiveErrorGuard()
    with predictions_path.open("w", encoding="utf-8") as sink:
        for index, row in enumerate(examples):
            error = None
            output = ""
            try:
                output = str(generate([{"role": "user", "content": (
                    "Complete this Python function. Return only the missing implementation. Do not repeat the prompt.\n\n"
                    + str(row["prompt"])
                )}], max_new) or "")
                completion = _human_eval_code(output, str(row["prompt"]))
                correct, detail = _run_humaneval_test(row, completion)
            except Exception as exc:
                correct, detail = False, str(exc)[:1200]
                error = str(exc)[:1200] or exc.__class__.__name__
                errors += 1
            passed += int(correct)
            guard.record(error)
            sink.write(json.dumps({
                "index": index, "task_id": row.get("task_id"), "correct": correct,
                "parse": "error" if error else ("pass" if correct else "fail"), "error": error,
                "detail": detail, "output": output[:6000],
            }, ensure_ascii=False) + "\n")
            if (index + 1) % 10 == 0 or index + 1 == len(examples):
                sink.flush()
            if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(examples):
                print("Iter " + str(index + 1) + "/" + str(len(examples)) + " · pass@1 "
                      + str(round(100 * passed / (index + 1), 2)) + "%", flush=True)
    total = len(examples)
    scored_total = total - errors
    lo, hi = wilson_interval(passed, scored_total) if scored_total else (None, None)
    return {
        "benchmark": "humaneval", "name": "HumanEval", "category": "coding",
        "reasoning_effort": request.get("reasoning_effort", "auto"),
        "dataset": "openai/openai_humaneval · openai_humaneval", "split": "test",
        "metric": "pass@1", "score": round(100 * passed / scored_total, 2) if scored_total else None,
        "ci95_low": round(100 * lo, 2) if lo is not None else None,
        "ci95_high": round(100 * hi, 2) if hi is not None else None,
        "correct": passed, "total": total, "scored_total": scored_total, "errors": errors,
        "coverage_rate": round(100 * scored_total / total, 2) if total else 0.0,
        "warnings": ([str(errors) + " generation or evaluation request(s) failed and were excluded from pass@1."] if errors else [])
                    + (["No valid completions were graded; pass@1 is unavailable."] if scored_total == 0 else []),
        "duration_seconds": round(time.monotonic() - started, 1),
        "requested_samples": int(request.get("max_samples", 100)), "seed": SHUFFLE_SEED,
        "runtime": request["runtime"], "model": request["model"],
        "predictions_file": predictions_path.name, "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sandbox": "Local Python subprocess · AST/import allowlist · CPU/memory/file limits",
    }




def _run_mbpp_tests(row: dict, code: str, timeout: int = 8) -> tuple[bool, str]:
    """Grade one MBPP completion. Compile errors, blocked imports, timeouts and failed asserts are wrong answers."""
    tests = row.get("test_list") or []
    if isinstance(tests, str):
        tests = [tests]
    setup = str(row.get("test_setup_code") or "")
    source = setup + "\n" + code + "\n" + "\n".join(str(test) for test in tests)
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, "Generated code has a syntax error: " + str(exc)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in CODING_BLOCKED_NAMES):
            return False, "Rejected unsafe identifier: " + node.id
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False, "Rejected private attribute access."
        if isinstance(node, ast.Import) and any(alias.name.split(".")[0] not in CODING_SAFE_IMPORTS for alias in node.names):
            return False, "Import is not allowed in the local MBPP runner."
        if isinstance(node, ast.ImportFrom) and (not node.module or node.module.split(".")[0] not in CODING_SAFE_IMPORTS):
            return False, "Import is not allowed in the local MBPP runner."
    runner = r"""
import builtins, importlib, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (5, 6))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except (ImportError, OSError, ValueError, AttributeError):
    pass
allowed = __ALLOWED__
def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in allowed:
        raise ImportError("Import blocked by Forge's MBPP runner: " + name)
    return importlib.import_module(name)
names = "abs all any bin bool bytearray bytes callable chr classmethod complex dict divmod enumerate filter float format frozenset int isinstance issubclass iter len list map max min next object oct ord pow property range repr reversed round set slice sorted staticmethod str sum super tuple zip __build_class__ BaseException Exception ArithmeticError AssertionError AttributeError IndexError KeyError LookupError NameError NotImplementedError OverflowError RuntimeError StopIteration TypeError ValueError ZeroDivisionError".split()
safe = {name: getattr(builtins, name) for name in names}
safe["__import__"] = safe_import
exec(compile(sys.stdin.read(), "<mbpp>", "exec"), {"__builtins__": safe})
"""
    runner = runner.replace("__ALLOWED__", repr(sorted(CODING_SAFE_IMPORTS)))
    try:
        result = subprocess.run([sys.executable, "-I", "-S", "-c", runner], input=source, text=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "Execution timed out after " + str(timeout) + " seconds."
    except OSError as exc:
        return False, "Local Python execution failed: " + str(exc)
    return result.returncode == 0, (result.stderr or result.stdout or "")[-1000:]


def run_mbpp_benchmark(request: dict, folder: Path, generate) -> dict:
    """Evaluate MBPP pass@1. A failed generation request is excluded; any wrong code counts as wrong."""
    from datasets import load_dataset
    started = time.monotonic()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    rows = load_dataset("google-research-datasets/mbpp", "sanitized", split="test").shuffle(seed=SHUFFLE_SEED)
    limit = min(int(request.get("max_samples", 100)), 500)
    examples = [dict(row) for row in rows.select(range(min(limit, len(rows))))]
    passed = errors = 0
    guard = _ConsecutiveErrorGuard()
    predictions_path = folder / request.get("predictions_file", "predictions/mbpp.jsonl")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    max_new = int(request.get("max_new_tokens") or 1024)
    with predictions_path.open("w", encoding="utf-8") as sink:
        for index, row in enumerate(examples):
            prompt = "Write a Python function to solve the task. Return code only.\n\n" + str(row.get("text", ""))
            output = ""
            error = None
            try:
                output = str(generate([{"role": "user", "content": prompt}], max_new) or "")
            except Exception as exc:
                error = str(exc)[:1000] or exc.__class__.__name__
            if error is None:
                correct, detail = _run_mbpp_tests(row, _human_eval_code(output, ""))
            else:
                correct, detail = False, error
                errors += 1
            guard.record(error)
            passed += int(correct)
            sink.write(json.dumps({"index": index, "correct": correct,
                                   "parse": "error" if error else ("pass" if correct else "fail"),
                                   "error": error, "detail": detail, "output": output[:6000]}, ensure_ascii=False) + "\n")
            if (index + 1) % 10 == 0 or index + 1 == len(examples):
                sink.flush()
                print("Iter " + str(index + 1) + "/" + str(len(examples)) + " · pass@1 " +
                      str(round(100 * passed / (index + 1), 2)) + "%", flush=True)
    total = len(examples)
    scored = total - errors
    lo, hi = wilson_interval(passed, scored) if scored else (None, None)
    return {"benchmark": "mbpp", "name": "MBPP", "category": "coding", "reasoning_effort": request.get("reasoning_effort", "auto"),
            "dataset": "google-research-datasets/mbpp · sanitized", "split": "test", "metric": "pass@1",
            "score": round(100 * passed / scored, 2) if scored else None,
            "ci95_low": round(100 * lo, 2) if lo is not None else None,
            "ci95_high": round(100 * hi, 2) if hi is not None else None,
            "correct": passed, "total": total, "scored_total": scored, "errors": errors,
            "coverage_rate": round(100 * scored / total, 2) if total else 0.0,
            "warnings": ([str(errors) + " generation request(s) failed and were excluded from pass@1."] if errors else []),
            "duration_seconds": round(time.monotonic() - started, 1), "requested_samples": limit,
            "seed": SHUFFLE_SEED, "runtime": request["runtime"], "model": request["model"],
            "predictions_file": predictions_path.name, "started_at": started_at,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sandbox": "Local subprocess with CPU, memory, file-size and timeout limits; not a hostile-code security boundary"}


def _swebench_patch(output: str) -> str:
    """Extract a unified diff without altering its patch contents."""
    text = str(output or "").strip()
    tick = chr(96) * 3
    if text.startswith(tick):
        first_newline = text.find("\n")
        last_fence = text.rfind(tick)
        if first_newline >= 0 and last_fence > first_newline:
            text = text[first_newline + 1:last_fence].strip()
    marker = text.find("diff --git ")
    if marker < 0:
        marker = text.find("--- a/")
    return text[marker:].strip() if marker >= 0 else ""


def run_swebench_benchmark(request: dict, folder: Path, generate) -> dict:
    """Generate SWE-bench patches, then grade them with the official SWE-bench Docker harness."""
    import shutil

    benchmark = request["benchmark"]
    info = BENCHMARKS[benchmark]
    dataset_name = info["dataset"]
    limit = min(int(request.get("max_samples", 25)), int(info["max_samples"]))
    started = time.monotonic()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    if not shutil.which("docker"):
        raise RuntimeError("SWE-bench needs a Docker-compatible container runtime. Install and start one, then retry.")
    try:
        import docker
        from datasets import load_dataset
        docker.from_env().ping()
    except Exception as exc:
        raise RuntimeError("SWE-bench setup is incomplete. Install the optional swebench package and datasets, and start a reachable Docker-compatible runtime. " + str(exc)[:300]) from exc

    rows = load_dataset(dataset_name, split="test").shuffle(seed=SHUFFLE_SEED)
    examples = [dict(row) for row in rows.select(range(min(limit, len(rows))))]
    predictions_path = folder / "swebench_predictions.jsonl"
    max_new = int(request.get("max_new_tokens") or 4096)
    guard = _ConsecutiveErrorGuard()
    generation_errors: list[dict] = []
    submitted_ids: list[str] = []
    model_name = str(request.get("model") or "Forge-model").replace("/", "__")
    with predictions_path.open("w", encoding="utf-8") as sink:
        for index, row in enumerate(examples):
            instance_id = str(row["instance_id"])
            issue = str(row.get("problem_statement") or "").strip()
            prompt = (
                "You are solving a real software maintenance issue. Produce a minimal, correct unified git diff "
                "that fixes the issue. Return only the patch, beginning with 'diff --git'. Do not use markdown fences.\n\n"
                "Repository: " + str(row.get("repo") or "") + "\n"
                "Base commit: " + str(row.get("base_commit") or "") + "\n\n"
                "Issue:\n" + issue + "\n\nPatch:"
            )
            try:
                output = str(generate([{"role": "user", "content": prompt}], max_new) or "")
            except Exception as exc:
                # A failed generation is excluded from grading, not scored as an unresolved patch.
                message = str(exc)[:300] or exc.__class__.__name__
                generation_errors.append({"instance_id": instance_id, "error": message})
                guard.record(message)
                continue
            guard.record(None)
            patch = _swebench_patch(output)
            submitted_ids.append(instance_id)
            sink.write(json.dumps({
                "instance_id": instance_id,
                "model_name_or_path": model_name,
                "model_patch": patch,
            }, ensure_ascii=False) + "\n")
            if (index + 1) % 5 == 0 or index + 1 == len(examples):
                sink.flush()
                print("FORGE_PROGRESS " + str(5 + round(35 * (index + 1) / max(1, len(examples))))
                      + " Generated " + str(index + 1) + "/" + str(len(examples)) + " SWE-bench patches", flush=True)

    if not submitted_ids:
        raise RuntimeError("No SWE-bench patches were generated; every generation request failed. " + generation_errors[0]["error"])
    run_id = "forge-" + str(request.get("id") or int(time.time())) + "-" + benchmark
    harness_log = folder / "swebench-harness.log"
    command = [
        sys.executable, "-m", "swebench.harness.run_evaluation",
        "--dataset_name", dataset_name, "--split", "test",
        "--predictions_path", str(predictions_path),
        "--instance_ids", *submitted_ids,
        "--max_workers", "1", "--timeout", "1800",
        "--cache_level", "env", "--run_id", run_id,
    ]
    print("FORGE_PROGRESS 40 Running official SWE-bench issue tests (one worker)", flush=True)
    with harness_log.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=str(folder), stdout=log, stderr=subprocess.STDOUT, text=True, check=False)
    report_path = folder / "logs" / "evaluation" / run_id / "results.json"
    if completed.returncode != 0 or not report_path.is_file():
        tail = harness_log.read_text(encoding="utf-8", errors="replace")[-3000:]
        raise RuntimeError("Official SWE-bench harness failed (exit " + str(completed.returncode) + "). " + tail)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    resolved = int(report.get("resolved_instances", report.get("resolved", 0)) or 0)
    total = int(report.get("total_instances", report.get("total", len(examples))) or len(examples))
    submitted = int(report.get("submitted_instances", len(examples)) or len(examples))
    score = round(100 * resolved / total, 2) if total else 0.0
    empty_patches = sum(1 for line in predictions_path.read_text(encoding="utf-8").splitlines()
                        if not json.loads(line).get("model_patch"))
    print("FORGE_PROGRESS 95 Official SWE-bench grading complete", flush=True)
    return {
        "benchmark": benchmark, "name": info["name"], "category": "coding",
        "dataset": dataset_name, "split": "test", "metric": info["metric"],
        "score": score, "correct": resolved, "total": total, "submitted": submitted,
        "scored_total": total, "errors": len(generation_errors),
        "coverage_rate": round(100 * total / len(examples), 2) if examples else 0.0,
        "warnings": ([str(len(generation_errors)) + " generation request(s) failed and were excluded from grading."] if generation_errors else []),
        "empty_patches": empty_patches,
        "duration_seconds": round(time.monotonic() - started, 1),
        "requested_samples": limit, "seed": SHUFFLE_SEED,
        "runtime": request["runtime"], "model": request["model"],
        "predictions_file": predictions_path.name, "harness_report": str(report_path.relative_to(folder)),
        "harness_log": harness_log.name, "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "harness": "Official SWE-bench Docker evaluation harness · max_workers=1",
    }



def _is_mlx_vlm_checkpoint(model_path: str) -> bool:
    """Detect common MLX-VLM architectures from local config or a Hub model ID."""
    path = Path(model_path).expanduser()
    markers = ("mistral3", "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "llava",
               "gemma3", "paligemma", "idefics", "smolvlm", "pixtral",
               "internvl", "minicpmv", "vision")
    identity = str(model_path).lower().replace("-", "_").replace(".", "_")
    config_path = path / "config.json" if path.is_dir() else None
    if not config_path or not config_path.is_file():
        return any(marker in identity for marker in markers)
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return any(marker in identity for marker in markers)
    model_type = str(config.get("model_type") or "").lower()
    architectures = " ".join(str(item) for item in config.get("architectures", [])).lower()
    return any(marker in model_type or marker in architectures for marker in markers) or bool(config.get("vision_config"))


def build_generator(request: dict):
    """Return one reusable generator for MLX-LM, MLX-VLM, Transformers, or a remote engine."""
    runtime = request["runtime"]
    if runtime == "mlx":
        model_path = str(request["model"])
        model_dir = Path(model_path).expanduser()
        if model_dir.is_dir() and (model_dir / "forge_ternary.json").is_file():
            temp = tempfile.TemporaryDirectory(prefix="forge-benchmark-ternary-")
            try:
                from ternary_runtime import materialize_ternary_model
                prepared = materialize_ternary_model(model_dir, Path(temp.name) / "model")
                model_path = prepared["model_path"]
                print("FORGE_PROGRESS 3 Reconstructed verified Forge Ternary export for MLX evaluation.", flush=True)
            except Exception:
                temp.cleanup()
                raise
            import atexit
            atexit.register(temp.cleanup)

        use_vlm = _is_mlx_vlm_checkpoint(model_path)
        state = {"model": None, "tokenizer": None, "sampler": None, "processor": None}

        def run_mlx(messages, max_tokens, image=None):
            if image:
                from vision_local import mlx_vision_generate
                return mlx_vision_generate(
                    model_path, request.get("adapter_path") or None, messages, image,
                    max_tokens, 0.0, 1.0,
                )
            if use_vlm:
                if state["model"] is None:
                    from mlx_vlm import load
                    try:
                        from mlx_vlm import apply_chat_template
                    except ImportError:
                        from mlx_vlm.prompt_utils import apply_chat_template
                    state["model"], state["processor"] = load(
                        model_path, adapter_path=request.get("adapter_path") or None
                    )
                    state["apply_chat_template"] = apply_chat_template
                prompt = state["apply_chat_template"](
                    state["processor"], state["model"].config, messages, num_images=0
                )
                from mlx_vlm import generate
                return generate(
                    state["model"], state["processor"], prompt,
                    max_tokens=max_tokens, temperature=0.0, verbose=False,
                )
            if state["model"] is None:
                from mlx_lm import load
                from mlx_lm.sample_utils import make_sampler
                state["model"], state["tokenizer"] = load(
                    model_path, adapter_path=request.get("adapter_path") or None
                )
                state["sampler"] = make_sampler(0.0)
            model, tokenizer = state["model"], state["tokenizer"]
            formatted, _reasoning_control = format_chat_prompt(tokenizer, messages, request.get("reasoning_effort", "auto"))
            from mlx_lm import generate
            return generate(model, tokenizer, prompt=formatted, max_tokens=max_tokens,
                            sampler=state["sampler"], verbose=False)

        return run_mlx
    if runtime == "transformers":
        def run_transformers(messages, max_tokens, image=None):
            if image:
                return transformers_vision_generate(
                    request["model"], request.get("adapter_path") or None, messages, image,
                    max_tokens=max_tokens, temperature=0.0, top_p=1.0,
                    reasoning_effort=request.get("reasoning_effort", "auto"),
                )
            return transformers_generate(
                request["model"], request.get("adapter_path") or None, messages,
                max_tokens=max_tokens, temperature=0.0, top_p=1.0,
                reasoning_effort=request.get("reasoning_effort", "auto"),
            )

        return run_transformers
    engine = remote_engine(runtime, request.get("endpoint"), request["model"], request.get("api_key"))

    def run_remote(messages, max_tokens, image=None):
        return engine.generate(messages, max_tokens=max_tokens, temperature=0.0, top_p=1.0, image=image, reasoning_effort=request.get("reasoning_effort", "auto"))

    return run_remote



BIGCODEBENCH_SAFE_IMPORTS = {
    "abc", "array", "bisect", "calendar", "cmath", "collections", "copy",
    "dataclasses", "datetime", "decimal", "enum", "fractions", "functools",
    "heapq", "itertools", "json", "math", "numbers", "operator", "random",
    "re", "statistics", "string", "textwrap", "time", "typing",
}


def _bigcodebench_import_roots(source: str) -> set[str]:
    """Read import roots from a small Python source string."""
    tree = ast.parse(source)
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def _bigcodebench_supported(row: dict) -> bool:
    """Keep tasks whose solution and test dependencies are available in stdlib."""
    try:
        raw_libs = row.get("libs") or "[]"
        libs = ast.literal_eval(raw_libs) if isinstance(raw_libs, str) else raw_libs
        if not isinstance(libs, (list, tuple, set)):
            return False
        required = {str(lib).split(".")[0] for lib in libs}
        test_imports = _bigcodebench_import_roots(str(row.get("test") or ""))
        allowed_tests = BIGCODEBENCH_SAFE_IMPORTS | {"unittest"}
        return (
            bool(row.get("entry_point"))
            and bool(row.get("complete_prompt"))
            and bool(row.get("test"))
            and required <= BIGCODEBENCH_SAFE_IMPORTS
            and test_imports <= allowed_tests
        )
    except (ValueError, SyntaxError, TypeError):
        return False


def _run_bigcodebench_test(solution: str, test_source: str, timeout: int = 25) -> tuple[bool, str]:
    """Run one BigCodeBench unittest file in a resource-limited local subprocess.

    This is a lightweight local execution boundary, not a VM or container
    against hostile code. Candidate source is AST-checked and imports are
    allowlisted before it is run with CPU/memory/file limits.
    """
    blocked_names = {
        "eval", "exec", "compile", "open", "input", "breakpoint", "globals",
        "locals", "vars", "getattr", "setattr", "delattr", "help", "dir",
        "__import__",
    }
    try:
        tree = ast.parse(solution)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in blocked_names):
                return False, "Rejected unsafe identifier: " + node.id
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                return False, "Rejected private/dunder attribute access."
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] not in BIGCODEBENCH_SAFE_IMPORTS:
                        return False, "Import is not supported by Forge's local BigCodeBench runner: " + alias.name
            if isinstance(node, ast.ImportFrom):
                if not node.module or node.module.split(".")[0] not in BIGCODEBENCH_SAFE_IMPORTS:
                    return False, "Import is not supported by Forge's local BigCodeBench runner: " + str(node.module)
    except SyntaxError as exc:
        return False, "Generated code has a syntax error: " + str(exc)

    runner = r"""
import builtins, importlib, io, json, resource, sys, types, unittest
try:
    resource.setrlimit(resource.RLIMIT_CPU, (20, 22))
    resource.setrlimit(resource.RLIMIT_AS, (1536 * 1024 * 1024, 1536 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (2 * 1024 * 1024, 2 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (48, 48))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except (ImportError, OSError, ValueError, AttributeError):
    pass

payload = json.loads(sys.stdin.read())
allowed = set(payload["allowed_imports"]) | {"unittest"}
def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if level or root not in allowed:
        raise ImportError("Import blocked by Forge's local BigCodeBench runner: " + name)
    return importlib.import_module(name)

namespace = types.ModuleType("forge_bigcodebench")
safe_builtins = dict(vars(builtins))
safe_builtins["__import__"] = safe_import
namespace.__dict__["__builtins__"] = safe_builtins
source = payload["solution"] + "\n\n" + payload["tests"]
exec(compile(source, "<forge-bigcodebench>", "exec"), namespace.__dict__, namespace.__dict__)
suite = unittest.defaultTestLoader.loadTestsFromModule(namespace)
stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
if result.testsRun == 0:
    print("No unit tests were discovered.", file=sys.stderr)
    raise SystemExit(2)
if not result.wasSuccessful():
    print(stream.getvalue(), file=sys.stderr)
    raise SystemExit(1)
print("Passed " + str(result.testsRun) + " unit test(s).")
"""
    payload = json.dumps({
        "solution": solution,
        "tests": test_source,
        "allowed_imports": sorted(BIGCODEBENCH_SAFE_IMPORTS),
    })
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", runner],
            input=payload, text=True, capture_output=True, timeout=timeout,
            cwd=str(Path(__file__).resolve().parent),
        )
        detail = (result.stderr or result.stdout or "")[-1600:]
        return result.returncode == 0, detail
    except subprocess.TimeoutExpired:
        return False, "Evaluation timed out after " + str(timeout) + " seconds."
    except OSError as exc:
        return False, "Local Python execution failed: " + str(exc)


def run_bigcodebench_benchmark(request: dict, folder: Path, generate) -> dict:
    """Evaluate BigCodeBench pass@1 on tasks with supported standard-library deps."""
    from datasets import load_dataset

    started = time.monotonic()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    rows = load_dataset("bigcode/bigcodebench", "default", split="v0.1.4")
    all_rows = [dict(row) for row in rows]
    eligible = [row for row in all_rows if _bigcodebench_supported(row)]
    if not eligible:
        raise RuntimeError("BigCodeBench did not return tasks supported by Forge's local evaluator.")
    import random
    random.Random(SHUFFLE_SEED).shuffle(eligible)
    requested = max(1, int(request.get("max_samples", 100)))
    examples = eligible[:min(requested, len(eligible))]
    passed = errors = 0
    predictions_path = folder / request.get("predictions_file", "predictions/bigcodebench.jsonl")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    max_new = int(request.get("max_new_tokens") or 2048)

    guard = _ConsecutiveErrorGuard()
    with predictions_path.open("w", encoding="utf-8") as sink:
        for index, row in enumerate(examples):
            output = ""
            error = None
            prefix = str(row.get("complete_prompt") or "")
            try:
                output = str(generate([{"role": "user", "content": (
                    "Complete the following Python function. Return only the missing implementation. "
                    "Do not repeat the prompt or use Markdown fences.\n\n" + prefix
                )}], max_new) or "")
                completion = _human_eval_code(output, prefix)
                if completion and not completion.lstrip().startswith(("import ", "from ", "def ", "class ")):
                    first_line = next((line for line in completion.splitlines() if line.strip()), "")
                    if first_line and not first_line.startswith((" ", "\t")):
                        completion = "\n".join(("    " + line if line.strip() else "") for line in completion.splitlines())
                solution = completion if completion.lstrip().startswith(("import ", "from ", "def ", "class ")) else prefix + completion
                correct, detail = _run_bigcodebench_test(solution, str(row["test"]))
            except Exception as exc:
                correct, detail = False, str(exc)[:1200]
                errors += 1
                error = str(exc)[:1200] or exc.__class__.__name__
            passed += int(correct)
            guard.record(error)
            sink.write(json.dumps({
                "index": index, "task_id": row.get("task_id"), "correct": correct,
                "parse": "error" if error else ("pass" if correct else "fail"),
                "error": error, "detail": detail, "output": output[:8000],
            }, ensure_ascii=False) + "\n")
            if (index + 1) % 10 == 0 or index + 1 == len(examples):
                sink.flush()
                print("FORGE_PROGRESS " + str(5 + round(88 * (index + 1) / max(1, len(examples))))
                      + " BigCodeBench " + str(index + 1) + "/" + str(len(examples)), flush=True)

    total = len(examples)
    scored_total = total - errors
    lo, hi = wilson_interval(passed, scored_total) if scored_total else (None, None)
    return {
        "benchmark": "bigcodebench", "name": "BigCodeBench", "category": "coding",
        "dataset": "bigcode/bigcodebench · v0.1.4", "split": "v0.1.4",
        "metric": "pass@1 · supported standard-library subset",
        "score": round(100 * passed / scored_total, 2) if scored_total else None,
        "ci95_low": round(100 * lo, 2) if lo is not None else None,
        "ci95_high": round(100 * hi, 2) if hi is not None else None,
        "correct": passed, "total": total, "scored_total": scored_total, "errors": errors,
        "coverage_rate": round(100 * scored_total / total, 2) if total else 0.0,
        "eligible_tasks": len(eligible), "unsupported_tasks": len(all_rows) - len(eligible),
        "warnings": ([str(errors) + " generation or evaluation request(s) failed and were excluded from pass@1."] if errors else [])
                    + ["Only tasks whose declared dependencies are in Forge's local standard-library allowlist are included."],
        "duration_seconds": round(time.monotonic() - started, 1),
        "requested_samples": requested, "seed": SHUFFLE_SEED,
        "runtime": request["runtime"], "model": request["model"],
        "predictions_file": predictions_path.name, "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sandbox": "Local Python subprocess · AST/import allowlist · CPU/memory/file limits (not a container sandbox)",
    }




LIVECODEBENCH_SAFE_IMPORTS = {
    "bisect", "collections", "decimal", "fractions", "functools", "heapq",
    "itertools", "math", "operator", "random", "re", "statistics", "string",
    "sys", "typing",
}


def _livecodebench_cases(raw: Any) -> list[tuple[str, str]]:
    """Normalize LiveCodeBench JSON test cases into stdin/stdout pairs."""
    if isinstance(raw, str):
        raw = json.loads(raw)
    if isinstance(raw, dict):
        inputs = raw.get("inputs", raw.get("input", []))
        outputs = raw.get("outputs", raw.get("output", []))
        if isinstance(inputs, str):
            inputs = [inputs]
        if isinstance(outputs, str):
            outputs = [outputs]
        if not isinstance(inputs, list) or not isinstance(outputs, list) or len(inputs) != len(outputs):
            raise ValueError("LiveCodeBench test data has mismatched input/output arrays.")
        return [(str(a), str(b)) for a, b in zip(inputs, outputs)]
    if isinstance(raw, list):
        pairs = []
        for item in raw:
            if isinstance(item, dict) and ("input" in item) and ("output" in item):
                pairs.append((str(item["input"]), str(item["output"])))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                pairs.append((str(item[0]), str(item[1])))
            else:
                raise ValueError("Unsupported LiveCodeBench test-case shape.")
        return pairs
    raise ValueError("Unsupported LiveCodeBench test-case data.")


def _livecodebench_supported(row: dict) -> bool:
    """Keep Python stdin/stdout tasks with parseable test cases."""
    try:
        metadata = row.get("metadata") or "{}"
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        language = str((metadata or {}).get("language") or "python").lower()
        if language not in {"python", "python3", "py"}:
            return False
        if row.get("starter_code"):
            return False
        cases = _livecodebench_cases(row.get("private_test_cases") or row.get("public_test_cases"))
        return bool(row.get("question_content") and cases)
    except (ValueError, TypeError, json.JSONDecodeError):
        return False


def _run_livecodebench_case(solution: str, stdin_data: str, timeout: int = 8) -> tuple[bool, str]:
    """Run a Python stdin/stdout solution with resource limits and stdlib-only imports.

    This is a lightweight local evaluator, not a security boundary for hostile code.
    """
    blocked_names = {
        "eval", "exec", "compile", "open", "breakpoint", "globals", "locals",
        "vars", "getattr", "setattr", "delattr", "help", "dir", "__import__",
    }
    try:
        tree = ast.parse(solution)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in blocked_names):
                return False, "Rejected unsafe identifier: " + node.id
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                return False, "Rejected private/dunder attribute access."
            if isinstance(node, ast.Import):
                if any(alias.name.split(".")[0] not in LIVECODEBENCH_SAFE_IMPORTS for alias in node.names):
                    return False, "Import is not supported by Forge's LiveCodeBench runner."
            if isinstance(node, ast.ImportFrom):
                if not node.module or node.module.split(".")[0] not in LIVECODEBENCH_SAFE_IMPORTS:
                    return False, "Import is not supported by Forge's LiveCodeBench runner."
    except SyntaxError as exc:
        return False, "Generated code has a syntax error: " + str(exc)

    runner = r"""
import builtins, importlib, io, json, resource, sys
try:
    resource.setrlimit(resource.RLIMIT_CPU, (6, 7))
    resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except (ImportError, OSError, ValueError, AttributeError):
    pass
payload = json.loads(sys.stdin.read())
allowed = set(payload["allowed_imports"])
def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in allowed:
        raise ImportError("Import blocked by Forge's LiveCodeBench runner: " + name)
    return importlib.import_module(name)
safe = {name: getattr(builtins, name) for name in (
    "abs all any bin bool bytearray bytes callable chr classmethod complex dict divmod "
    "enumerate filter float format frozenset int isinstance issubclass iter len list map "
    "max min next object oct ord pow property range repr reversed round set slice sorted "
    "staticmethod str sum super tuple zip __build_class__ BaseException Exception "
    "ArithmeticError AssertionError AttributeError IndexError KeyError LookupError "
    "NameError NotImplementedError OverflowError RuntimeError StopIteration TypeError "
    "ValueError ZeroDivisionError input print"
).split()}
safe["__import__"] = safe_import
sys.stdin = io.StringIO(payload["stdin"])
captured = io.StringIO()
sys.stdout = captured
namespace = {"__builtins__": safe, "__name__": "__main__"}
exec(compile(payload["solution"], "<livecodebench>", "exec"), namespace, namespace)
sys.stdout = sys.__stdout__
print(captured.getvalue(), end="")
"""
    payload = json.dumps({
        "solution": solution,
        "stdin": stdin_data,
        "allowed_imports": sorted(LIVECODEBENCH_SAFE_IMPORTS),
    })
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", runner],
            input=payload, text=True, capture_output=True, timeout=timeout,
            cwd=str(Path(__file__).resolve().parent),
        )
        detail = (result.stderr or result.stdout or "")[-1200:]
        return result.returncode == 0, result.stdout if result.returncode == 0 else detail
    except subprocess.TimeoutExpired:
        return False, "Execution timed out after " + str(timeout) + " seconds."
    except OSError as exc:
        return False, "Local Python execution failed: " + str(exc)


def run_livecodebench_benchmark(request: dict, folder: Path, generate) -> dict:
    """Run the LiveCodeBench code-generation slice supported by Forge's local Python runner."""
    from datasets import load_dataset

    started = time.monotonic()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    release = str(request.get("livecodebench_release") or "v6")
    rows = load_dataset("bzantium/livecodebench", release, split="test")
    all_rows = [dict(row) for row in rows]
    eligible = [row for row in all_rows if _livecodebench_supported(row)]
    if not eligible:
        raise RuntimeError("LiveCodeBench returned no tasks supported by Forge's Python stdin/stdout evaluator.")
    import random
    random.Random(SHUFFLE_SEED).shuffle(eligible)
    requested = max(1, int(request.get("max_samples", 100)))
    examples = eligible[:min(requested, len(eligible))]
    passed = errors = 0
    predictions_path = folder / request.get("predictions_file", "predictions/livecodebench.jsonl")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    max_new = int(request.get("max_new_tokens") or 4096)

    guard = _ConsecutiveErrorGuard()
    with predictions_path.open("w", encoding="utf-8") as sink:
        for index, row in enumerate(examples):
            output = ""
            error = None
            case_results = []
            prompt = (
                "Solve this competitive-programming problem in Python 3. Return a complete program "
                "that reads from standard input and writes to standard output. Return code only; "
                "do not use Markdown fences.\n\n"
                + str(row.get("question_title") or "") + "\n\n"
                + str(row.get("question_content") or "")
            )
            if row.get("public_test_cases"):
                prompt += "\n\nPublic examples:\n" + str(row["public_test_cases"])
            try:
                output = str(generate([{"role": "user", "content": prompt}], max_new) or "")
                solution = _human_eval_code(output, "")
                cases = _livecodebench_cases(row.get("private_test_cases") or row.get("public_test_cases")) if solution else []
                for case_input, expected in cases:
                    ok, actual = _run_livecodebench_case(solution, case_input)
                    normalized_actual = re.sub(r"\s+", " ", actual).strip()
                    normalized_expected = re.sub(r"\s+", " ", expected).strip()
                    case_results.append(ok and normalized_actual == normalized_expected)
                    if not case_results[-1]:
                        break
                correct = bool(case_results) and all(case_results)
                detail = ("Passed " + str(sum(case_results)) + "/" + str(len(cases)) + " test case(s).") if solution else "The model returned an empty Python program."
            except Exception as exc:
                correct, detail = False, str(exc)[:1200]
                errors += 1
                error = str(exc)[:1200] or exc.__class__.__name__
            passed += int(correct)
            guard.record(error)
            sink.write(json.dumps({
                "index": index, "question_id": row.get("question_id"),
                "parse": "error" if error else ("pass" if correct else "fail"),
                "contest_date": row.get("contest_date"), "platform": row.get("platform"),
                "difficulty": row.get("difficulty"), "correct": correct,
                "error": error, "detail": detail, "output": output[:8000],
            }, ensure_ascii=False) + "\n")
            if (index + 1) % 5 == 0 or index + 1 == len(examples):
                sink.flush()
                print("FORGE_PROGRESS " + str(5 + round(88 * (index + 1) / max(1, len(examples))))
                      + " LiveCodeBench " + str(index + 1) + "/" + str(len(examples)), flush=True)

    total = len(examples)
    scored_total = total - errors
    lo, hi = wilson_interval(passed, scored_total) if scored_total else (None, None)
    return {
        "benchmark": "livecodebench", "name": "LiveCodeBench", "category": "coding",
        "dataset": "bzantium/livecodebench · " + release + " (official LiveCodeBench schema mirror)",
        "split": "test", "metric": "pass@1 · Forge Python stdin/stdout subset",
        "score": round(100 * passed / scored_total, 2) if scored_total else None,
        "ci95_low": round(100 * lo, 2) if lo is not None else None,
        "ci95_high": round(100 * hi, 2) if hi is not None else None,
        "correct": passed, "total": total, "scored_total": scored_total, "errors": errors,
        "coverage_rate": round(100 * scored_total / total, 2) if total else 0.0,
        "eligible_tasks": len(eligible), "unsupported_tasks": len(all_rows) - len(eligible),
        "warnings": ["Forge evaluates only Python stdin/stdout tasks with supported test-case formats; this is not the full official LiveCodeBench score.",
                     "Generated code runs in a resource-limited local subprocess, not a hardened container sandbox."]
                    + ([str(errors) + " generation or execution error(s) were excluded from pass@1."] if errors else []),
        "duration_seconds": round(time.monotonic() - started, 1),
        "requested_samples": requested, "seed": SHUFFLE_SEED,
        "runtime": request["runtime"], "model": request["model"],
        "predictions_file": predictions_path.name, "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sandbox": "Local Python subprocess · stdlib import allowlist · CPU/memory/file limits (not a container sandbox)",
    }



def run_suite(request: dict, folder: Path, generate=None) -> dict:
    """Run selected benchmark families sequentially, sharing one model adapter."""
    selected = list(dict.fromkeys(request.get("benchmarks") or []))
    if not selected:
        raise ValueError("Choose at least one benchmark for the suite.")
    if any(key not in BENCHMARKS for key in selected):
        raise ValueError("The suite contains an unsupported benchmark.")
    if any(key.startswith("swebench_") for key in selected):
        raise ValueError("SWE-bench is not supported by Forge's native benchmark runner.")
    if "gdpval" in selected:
        raise ValueError("GDPval work-product evaluation requires a dedicated GDPval run.")

    started = time.monotonic()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    results = []
    generate = generate or build_generator(request)
    predictions_dir = folder / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    limit = int(request.get("max_samples", 100))

    for index, benchmark in enumerate(selected):
        progress = 5 + round(88 * index / max(1, len(selected)))
        print("FORGE_PROGRESS " + str(progress) + " Running " + BENCHMARKS[benchmark]["name"], flush=True)
        child = dict(request)
        child.update({
            "benchmark": benchmark,
            "max_samples": min(limit, int(BENCHMARKS[benchmark].get("max_samples", limit))),
            "requested_samples": limit,
            "predictions_file": "predictions/" + benchmark + ".jsonl",
        })
        try:
            if benchmark == "humaneval":
                result = run_humaneval_benchmark(child, folder, generate)
            elif benchmark == "mbpp":
                result = run_mbpp_benchmark(child, folder, generate)
            elif benchmark == "bigcodebench":
                result = run_bigcodebench_benchmark(child, folder, generate)
            elif benchmark == "livecodebench":
                result = run_livecodebench_benchmark(child, folder, generate)
            else:
                result = run_qa_benchmark(child, folder, generate)
            result["status"] = "completed"
        except Exception as exc:
            result = {
                "benchmark": benchmark, "name": BENCHMARKS[benchmark]["name"],
                "category": BENCHMARKS[benchmark].get("category"), "status": "failed",
                "error": str(exc)[:1200],
            }
        results.append(result)
        done = index + 1
        print("FORGE_PROGRESS " + str(5 + round(88 * done / len(selected))) + " Finished "
              + BENCHMARKS[benchmark]["name"], flush=True)

    completed = sum(item.get("status") == "completed" for item in results)
    failed = len(results) - completed
    return {
        "benchmark": "suite", "name": "Benchmark suite",
        "model": request["model"], "runtime": request["runtime"], "reasoning_effort": request.get("reasoning_effort", "auto"),
        "benchmarks": results, "completed": completed, "failed": failed,
        "duration_seconds": round(time.monotonic() - started, 1),
        "requested_samples_per_benchmark": limit,
        "sample_seed": SHUFFLE_SEED,
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "benchmark_manifest": [
            {"benchmark": key, "name": BENCHMARKS[key]["name"], "dataset": BENCHMARKS[key].get("dataset"),
             "split": BENCHMARKS[key].get("split"), "metric": BENCHMARKS[key].get("metric"),
             "sample_cap": BENCHMARKS[key].get("max_samples")}
            for key in selected
        ],
        "score_policy": "Scores remain separate by benchmark. Failed runs and unscored samples are reported, not converted to zero or pooled across incompatible metrics.",
    }




def main() -> int:
    request = json.load(sys.stdin)
    benchmark = request["benchmark"]
    if benchmark == "suite":
        output_path = Path(request["output"])
        result = run_suite(request, output_path.parent, build_generator(request))
        previous = json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else {}
        previous.update(result)
        output_path.write_text(json.dumps(previous, indent=2), encoding="utf-8")
        print("FORGE_RESULT " + json.dumps(result, separators=(",", ":")), flush=True)
        return 0
    if benchmark not in BENCHMARKS:
        raise ValueError("Unsupported benchmark.")
    if benchmark.startswith("swebench_"):
        output_path = Path(request["output"])
        result = run_swebench_benchmark(request, output_path.parent, build_generator(request))
    elif benchmark == "gdpval":
        from gdpval_eval import run_gdpval_tasks
        output_path = Path(request["output"])
        cache_dir = Path(request.get("gdpval_cache_dir") or (output_path.parent / "gdpval_cache"))
        result = run_gdpval_tasks(request, output_path.parent, build_generator(request), cache_dir)
    elif benchmark == "humaneval":
        output_path = Path(request["output"])
        result = run_humaneval_benchmark(request, output_path.parent, build_generator(request))
    elif benchmark == "mbpp":
        output_path = Path(request["output"])
        result = run_mbpp_benchmark(request, output_path.parent, build_generator(request))
    elif benchmark == "bigcodebench":
        output_path = Path(request["output"])
        result = run_bigcodebench_benchmark(request, output_path.parent, build_generator(request))
    elif benchmark == "livecodebench":
        output_path = Path(request["output"])
        result = run_livecodebench_benchmark(request, output_path.parent, build_generator(request))
    else:
        output_path = Path(request["output"])
        result = run_qa_benchmark(request, output_path.parent, build_generator(request))
    previous = json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else {}
    previous.update(result)
    output_path.write_text(json.dumps(previous, indent=2), encoding="utf-8")
    print("FORGE_RESULT " + json.dumps(result, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("Evaluation failed: " + str(exc), file=sys.stderr, flush=True)
        raise SystemExit(1)

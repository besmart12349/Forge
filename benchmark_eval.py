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
from engines import DEFAULT_OLLAMA, remote_engine, transformers_generate, transformers_vision_generate  # noqa: E402

SHUFFLE_SEED = 42
MAX_CONSECUTIVE_ERRORS = 5
UNPARSED_WARNING_RATE = 0.10
DEFAULT_MAX_NEW_TOKENS = {"choice": 256, "number": 768, "text": 512}
SCORER_NAME = "bench_scoring v" + PROMPT_VERSION

BENCHMARKS = {
    "humaneval": {
        "name": "HumanEval", "dataset": "openai/openai_humaneval · openai_humaneval",
        "split": "test", "metric": "pass@1", "runner": "code", "category": "coding",
        "max_samples": 164,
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
    "gpqa_diamond": "expert_reasoning",
}.items():
    BENCHMARKS[_benchmark_id].setdefault("category", _category)


SUPPORTED_BENCHMARKS = tuple(BENCHMARKS)


def load_examples(benchmark: str, limit: int) -> list[dict]:
    """Return a seeded, reproducible sample of benchmark rows, in a fixed order."""
    from datasets import load_dataset
    if benchmark.startswith("swebench_") or benchmark == "humaneval":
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
        accepted = example.extra.get("accepted_answers") or [example.gold]
        correct = any(
            text_answers_equal(output, str(answer))
            or (example.extra.get("relaxed_numeric") and relaxed_numeric_equal(output, str(answer)))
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

    Per-item failures are recorded and counted as wrong. MAX_CONSECUTIVE_ERRORS
    failures in a row stop the run, so a bad key or dead server fails fast
    instead of spending an hour on errors.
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
    correct = errors = unparsed = truncated = consecutive = 0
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
            if example.subject is not None:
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
            sink.flush()
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                raise RuntimeError("Stopped after " + str(MAX_CONSECUTIVE_ERRORS) + " failed requests in a row. First error: " + str(first_error))
            if done == 1 or done % 5 == 0 or done == total:
                print("Iter " + str(done) + "/" + str(total) + " · accuracy " + str(round(100 * correct / done, 2))
                      + "% · errors " + str(errors), flush=True)
    lo, hi = wilson_interval(correct, total)
    warnings = []
    if total and unparsed / total > UNPARSED_WARNING_RATE:
        warnings.append("High unparsed rate (" + str(round(100 * unparsed / total)) + "%): the model did not state a clear answer. "
                        "Check the chat template, or raise max new tokens for reasoning models.")
    if truncated:
        warnings.append(str(truncated) + " response(s) ended inside a <think> block. Raise max new tokens so reasoning can finish.")
    if errors:
        warnings.append(str(errors) + " request(s) failed and were scored as wrong.")
    result = {
        "benchmark": benchmark, "name": info["name"], "category": info.get("category"),
        "dataset": info["dataset"], "split": info["split"],
        "metric": info["metric"], "score": round(100 * correct / total, 2) if total else 0,
        "ci95_low": round(100 * lo, 2), "ci95_high": round(100 * hi, 2),
        "correct": correct, "total": total, "errors": errors, "unparsed": unparsed, "truncated": truncated,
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
    allowed_imports = {
        "math", "typing", "collections", "itertools", "functools", "heapq",
        "bisect", "operator", "string", "re", "statistics", "fractions",
        "decimal", "cmath",
    }
    blocked_names = {
        "eval", "exec", "compile", "open", "input", "breakpoint", "globals",
        "locals", "vars", "getattr", "setattr", "delattr", "help", "dir",
    }
    try:
        tree = ast.parse("def forge_candidate():\n" + (completion or "    pass"))
        for node in ast.walk(tree):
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
allowed = {"math", "typing", "collections", "itertools", "functools", "heapq",
           "bisect", "operator", "string", "re", "statistics", "fractions",
           "decimal", "cmath"}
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
                errors += 1
            passed += int(correct)
            sink.write(json.dumps({
                "index": index, "task_id": row.get("task_id"), "correct": correct,
                "parse": "pass" if correct else "fail", "error": error,
                "detail": detail, "output": output[:6000],
            }, ensure_ascii=False) + "\n")
            if index == 0 or (index + 1) % 5 == 0 or index + 1 == len(examples):
                print("Iter " + str(index + 1) + "/" + str(len(examples)) + " · pass@1 "
                      + str(round(100 * passed / (index + 1), 2)) + "%", flush=True)
    total = len(examples)
    lo, hi = wilson_interval(passed, total)
    return {
        "benchmark": "humaneval", "name": "HumanEval", "category": "coding",
        "dataset": "openai/openai_humaneval · openai_humaneval", "split": "test",
        "metric": "pass@1", "score": round(100 * passed / total, 2) if total else 0,
        "ci95_low": round(100 * lo, 2), "ci95_high": round(100 * hi, 2),
        "correct": passed, "total": total, "errors": errors,
        "duration_seconds": round(time.monotonic() - started, 1),
        "requested_samples": int(request.get("max_samples", 100)), "seed": SHUFFLE_SEED,
        "runtime": request["runtime"], "model": request["model"],
        "predictions_file": predictions_path.name, "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sandbox": "Local Python subprocess · AST/import allowlist · CPU/memory/file limits",
    }


def build_generator(request: dict):
    """Return one reusable generate(messages, max_tokens, image=None) adapter."""
    runtime = request["runtime"]
    if runtime == "mlx":
        state = {"model": None, "tokenizer": None, "sampler": None}

        def run_mlx(messages, max_tokens, image=None):
            if image:
                from vision_local import mlx_vision_generate
                return mlx_vision_generate(
                    request["model"], request.get("adapter_path") or None, messages, image,
                    max_tokens, 0.0, 1.0,
                )
            if state["model"] is None:
                from mlx_lm import load
                from mlx_lm.sample_utils import make_sampler
                state["model"], state["tokenizer"] = load(
                    request["model"], adapter_path=request.get("adapter_path") or None
                )
                state["sampler"] = make_sampler(0.0)
            model, tokenizer = state["model"], state["tokenizer"]
            if getattr(tokenizer, "chat_template", None):
                formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                formatted = "\n\n".join(m["role"].capitalize() + ": " + m["content"] for m in messages) + "\n\nAssistant:"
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
                )
            return transformers_generate(
                request["model"], request.get("adapter_path") or None, messages,
                max_tokens=max_tokens, temperature=0.0, top_p=1.0,
            )

        return run_transformers
    engine = remote_engine(runtime, request.get("endpoint"), request["model"], request.get("api_key"))

    def run_remote(messages, max_tokens, image=None):
        return engine.generate(messages, max_tokens=max_tokens, temperature=0.0, top_p=1.0, image=image)

    return run_remote


def run_suite(request: dict, folder: Path, generate=None) -> dict:
    """Run selected benchmark families sequentially, sharing one model adapter."""
    selected = list(dict.fromkeys(request.get("benchmarks") or []))
    if not selected:
        raise ValueError("Choose at least one benchmark for the suite.")
    if any(key not in BENCHMARKS for key in selected):
        raise ValueError("The suite contains an unsupported benchmark.")
    if any(key.startswith("swebench_") for key in selected):
        raise ValueError("SWE-bench is not supported by Forge's native benchmark runner.")

    started = time.monotonic()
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
            "predictions_file": "predictions/" + benchmark + ".jsonl",
        })
        try:
            if benchmark == "humaneval":
                result = run_humaneval_benchmark(child, folder, generate)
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
        "model": request["model"], "runtime": request["runtime"],
        "benchmarks": results, "completed": completed, "failed": failed,
        "duration_seconds": round(time.monotonic() - started, 1),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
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
    if benchmark == "humaneval":
        output_path = Path(request["output"])
        result = run_humaneval_benchmark(request, output_path.parent, build_generator(request))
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

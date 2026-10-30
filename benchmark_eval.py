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
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_scoring import (  # noqa: E402
    LETTERS, PROMPT_VERSION, Example, numbers_equal, parse_choice, parse_number, prepare_example, wilson_interval,
)
from engines import DEFAULT_OLLAMA, remote_engine, transformers_generate  # noqa: E402

SHUFFLE_SEED = 42
MAX_CONSECUTIVE_ERRORS = 5
UNPARSED_WARNING_RATE = 0.10
DEFAULT_MAX_NEW_TOKENS = {"choice": 256, "number": 768}
SCORER_NAME = "bench_scoring v" + PROMPT_VERSION

BENCHMARKS = {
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
    "swebench_lite": {
        "name": "SWE-bench Lite",
        "dataset": "SWE-bench/SWE-bench_Lite",
        "split": "test",
        "metric": "Issues resolved (%)",
        "max_samples": 300,
    },
    "swebench_verified": {
        "name": "SWE-bench Verified",
        "dataset": "SWE-bench/SWE-bench_Verified",
        "split": "test",
        "metric": "Issues resolved (%)",
        "max_samples": 500,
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
SUPPORTED_BENCHMARKS = tuple(BENCHMARKS)


def load_examples(benchmark: str, limit: int) -> list[dict]:
    """Return a seeded, reproducible sample of benchmark rows, in a fixed order."""
    from datasets import load_dataset
    if benchmark.startswith("swebench_"):
        raise ValueError("SWE-bench is run through the agent runner, not the question-answering scorer.")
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
    predictions_path = folder / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as sink:
        for position, row in enumerate(items):
            done = position + 1
            example = prepare_example(benchmark, row)
            item_started = time.monotonic()
            error = None
            output = ""
            try:
                output = str(generate([{"role": "user", "content": example.prompt}], max_new) or "")
                consecutive = 0
            except Exception as exc:  # recorded per item; see MAX_CONSECUTIVE_ERRORS
                error = str(exc)[:500] or exc.__class__.__name__
                first_error = first_error or error
                consecutive += 1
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
        "benchmark": benchmark, "name": info["name"], "dataset": info["dataset"], "split": info["split"],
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


def run_swebench(request: dict) -> int:
    benchmark = request["benchmark"]
    info = BENCHMARKS[benchmark]
    count = min(int(request["max_samples"]), int(info["max_samples"]))
    subset = "lite" if benchmark == "swebench_lite" else "verified"
    dataset_id = info["dataset"].split(" · ")[0]
    folder = Path(request["output"]).parent.resolve()
    predictions_dir = folder / "predictions"
    predictions_dir.mkdir(exist_ok=True)

    from minisweagent.config import builtin_config_dir
    import yaml

    base_config = builtin_config_dir / "benchmarks" / "swebench.yaml"
    if not base_config.exists():
        raise RuntimeError("Mini-SWE-agent is installed, but its SWE-bench configuration is missing.")
    overlay_path = folder / "swebench-model.yaml"
    endpoint = request.get("endpoint") or ""
    if request["runtime"] == "mlx":
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        endpoint = "http://127.0.0.1:" + str(port) + "/v1"
        model_command = [sys.executable, "-m", "mlx_lm.server", "--model", request["model"], "--host", "127.0.0.1", "--port", str(port)]
        if request.get("adapter_path"):
            model_command.extend(["--adapter-path", request["adapter_path"]])
        model_process = subprocess.Popen(model_command, cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                if model_process.poll() is not None:
                    raise RuntimeError("The local MLX server stopped before it became ready.")
                try:
                    with urllib.request.urlopen(endpoint + "/models", timeout=2):
                        break
                except Exception:
                    time.sleep(2)
            else:
                raise RuntimeError("Timed out waiting for the local MLX model server to load.")
        except Exception:
            model_process.terminate()
            model_process.wait(timeout=10)
            raise
    else:
        model_process = None
        if request["runtime"] == "ollama" and not endpoint:
            endpoint = DEFAULT_OLLAMA
        if endpoint and not endpoint.rstrip("/").endswith("/v1"):
            endpoint = endpoint.rstrip("/") + "/v1"

    if not endpoint:
        raise ValueError("SWE-bench needs a model runtime endpoint.")
    overlay = {
        "model": {
            "model_class": "litellm",
            "model_name": "openai/" + request["model"],
            "model_kwargs": {"api_base": endpoint},
        },
        "agent": {"cost_limit": float(request.get("cost_limit", 0.5))},
        "environment": {"environment_class": "docker"},
    }
    overlay_path.write_text(yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8")
    mini_extra = Path(sys.prefix) / "bin" / "mini-extra"
    located = shutil.which("mini-extra")
    if not mini_extra.is_file() and located:
        mini_extra = Path(located)
    if not mini_extra.is_file():
        if model_process:
            model_process.terminate()
            model_process.wait(timeout=10)
        raise RuntimeError("SWE-bench agent runner is missing. Restart Forge to install its added requirements.")
    env = os.environ.copy()
    if request.get("api_key"):
        env["OPENAI_API_KEY"] = request["api_key"]
    elif request["runtime"] == "mlx":
        env["OPENAI_API_KEY"] = "forge-local"
    command = [
        str(mini_extra), "swebench", "--config", str(base_config), "--config", str(overlay_path),
        "--model", "openai/" + request["model"], "--subset", subset, "--split", "test",
        "--slice", "0:" + str(count), "--workers", "1", "--output", str(predictions_dir),
    ]
    try:
        print("FORGE_PROGRESS 5 Loading SWE-bench task set", flush=True)
        print("SWE Agent starting · " + str(count) + " issue(s) · Docker execution", flush=True)
        agent = subprocess.Popen(command, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        assert agent.stdout is not None
        for line in agent.stdout:
            if line.strip():
                print(line.rstrip()[-900:], flush=True)
        code = agent.wait()
        if code:
            raise RuntimeError("SWE agent exited with code " + str(code) + ". See the run log for details.")
        prediction_file = predictions_dir / "preds.json"
        if not prediction_file.exists():
            candidates = list(predictions_dir.glob("preds*.json"))
            if not candidates:
                raise RuntimeError("SWE agent completed without writing a predictions file.")
            prediction_file = candidates[0]
        print("FORGE_PROGRESS 35 Patch generation complete · " + str(count) + " issue(s)", flush=True)
        print("Starting official SWE-bench Docker grader…", flush=True)
        print("FORGE_PROGRESS 40 Official Docker grader running", flush=True)
        grader = [sys.executable, "-m", "swebench.harness.run_evaluation", "--dataset_name", dataset_id, "--predictions_path", str(prediction_file), "--max_workers", "1", "--run_id", str(request["id"]), "--cache_level", "env", "--clean", "True"]
        result = subprocess.Popen(grader, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        assert result.stdout is not None
        for line in result.stdout:
            if line.strip():
                print(line.rstrip()[-900:], flush=True)
        code = result.wait()
        if code:
            raise RuntimeError("Official SWE-bench grader exited with code " + str(code) + ". Check Docker and the SWE-bench logs.")
        result_paths = list((folder / "logs" / "evaluation").glob("*/results.json"))
        if not result_paths:
            raise RuntimeError("SWE-bench finished but its results.json file was not found.")
        report = json.loads(result_paths[0].read_text(encoding="utf-8"))
        resolved = report.get("resolved_ids") or report.get("resolved", [])
        resolved_count = len(resolved) if isinstance(resolved, list) else int(resolved or 0)
        total_count = int(report.get("submitted_instances", count) or count)
        for key in ("submitted_ids", "submitted_instances", "total_instances"):
            value = report.get(key)
            if isinstance(value, list):
                total_count = len(value)
                break
            if isinstance(value, int) and value > 0:
                total_count = value
                break
        score = round(resolved_count * 100 / total_count, 2) if total_count else 0
        output = {
            "benchmark": benchmark, "name": info["name"], "dataset": info["dataset"], "split": info["split"],
            "metric": info["metric"], "score": score, "correct": resolved_count, "total": total_count,
            "requested_samples": count, "runtime": request["runtime"], "model": request["model"],
        }
        output_path = Path(request["output"])
        previous = json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else {}
        previous.update(output)
        output_path.write_text(json.dumps(previous, indent=2), encoding="utf-8")
        print("FORGE_PROGRESS 98 Official grading complete · compiling results", flush=True)
        print("FORGE_RESULT " + json.dumps(output, separators=(",", ":")), flush=True)
        return 0
    finally:
        if model_process and model_process.poll() is None:
            model_process.terminate()
            try:
                model_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                model_process.kill()



def build_generator(request: dict):
    """Return generate(messages, max_tokens) -> str for the requested engine. Decoding is greedy everywhere."""
    runtime = request["runtime"]
    if runtime == "mlx":
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        model, tokenizer = load(request["model"], adapter_path=request.get("adapter_path") or None)
        sampler = make_sampler(0.0)

        def run_mlx(messages, max_tokens):
            if getattr(tokenizer, "chat_template", None):
                formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                formatted = "\n\n".join(m["role"].capitalize() + ": " + m["content"] for m in messages) + "\n\nAssistant:"
            return generate(model, tokenizer, prompt=formatted, max_tokens=max_tokens, sampler=sampler, verbose=False)

        return run_mlx
    if runtime == "transformers":
        def run_transformers(messages, max_tokens):
            return transformers_generate(request["model"], request.get("adapter_path") or None, messages, max_tokens=max_tokens, temperature=0.0, top_p=1.0)

        return run_transformers
    engine = remote_engine(runtime, request.get("endpoint"), request["model"], request.get("api_key"))

    def run_remote(messages, max_tokens):
        return engine.generate(messages, max_tokens=max_tokens, temperature=0.0, top_p=1.0)

    return run_remote


def main() -> int:
    request = json.load(sys.stdin)
    benchmark = request["benchmark"]
    if benchmark not in BENCHMARKS:
        raise ValueError("Unsupported benchmark.")
    if benchmark.startswith("swebench_"):
        return run_swebench(request)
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

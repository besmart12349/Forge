#!/usr/bin/env python3
"""Run a small, reproducible slice of public language-model benchmarks."""
from __future__ import annotations
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BENCHMARKS = {
    "arc_challenge": {
        "name": "ARC-Challenge",
        "dataset": "allenai/ai2_arc · ARC-Challenge",
        "split": "test",
        "metric": "Multiple-choice accuracy",
    },
    "hellaswag": {
        "name": "HellaSwag",
        "dataset": "Rowan/hellaswag",
        "split": "validation",
        "metric": "Multiple-choice accuracy",
    },
    "gsm8k": {
        "name": "GSM8K",
        "dataset": "openai/gsm8k · main",
        "split": "test",
        "metric": "Exact final-answer accuracy",
    },
    "mmlu": {
        "name": "MMLU",
        "dataset": "cais/mmlu · all",
        "split": "test",
        "metric": "Multiple-choice accuracy",
    },
    "gpqa_diamond": {
        "name": "GPQA Diamond",
        "dataset": "Idavidrein/gpqa · gpqa_diamond",
        "split": "train",
        "metric": "Multiple-choice accuracy",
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
}

def load_examples(benchmark: str, limit: int):
    from datasets import load_dataset
    if benchmark == "swebench_lite" or benchmark == "swebench_verified":
        raise ValueError("SWE-bench is run through the agent runner, not the question-answering scorer.")
    if benchmark == "mmlu":
        rows = load_dataset("cais/mmlu", "all", split="test")
    elif benchmark == "gpqa_diamond":
        rows = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    elif benchmark == "arc_challenge":
        rows = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    elif benchmark == "hellaswag":
        rows = load_dataset("Rowan/hellaswag", split="validation")
    elif benchmark == "gsm8k":
        rows = load_dataset("openai/gsm8k", "main", split="test")
    else:
        raise ValueError("Unknown public benchmark: " + benchmark)
    rows = rows.shuffle(seed=42)
    return rows.select(range(min(limit, len(rows))))

def prepare_example(benchmark: str, row: dict):
    if benchmark == "arc_challenge":
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        options = "\n".join(str(label) + ". " + str(text) for label, text in zip(labels, texts))
        gold = str(row["answerKey"]).strip().upper()
        prompt = "Answer the multiple-choice science question. Return only the letter of the best answer.\n\nQuestion: " + str(row["question"]) + "\n" + options + "\nAnswer:"
        return prompt, gold, "choice"
    if benchmark == "hellaswag":
        endings = row["endings"]
        options = "\n".join(chr(65 + i) + ". " + str(text) for i, text in enumerate(endings))
        gold = chr(65 + int(row["label"]))
        prompt = "Choose the most plausible ending for the scenario. Return only the letter.\n\n" + str(row["ctx"]) + "\n" + options + "\nAnswer:"
        return prompt, gold, "choice"
    if benchmark == "mmlu":
        labels = ["A", "B", "C", "D"]
        choices = list(row["choices"])
        options = "\n".join(label + ". " + str(text) for label, text in zip(labels, choices))
        gold = labels[int(row["answer"])] if not isinstance(row["answer"], str) else str(row["answer"]).upper()
        subject = str(row.get("subject", "general knowledge")).replace("_", " ")
        prompt = "Answer this multiple-choice " + subject + " question. Return only the letter of the best answer.\n\nQuestion: " + str(row["question"]) + "\n" + options + "\nAnswer:"
        return prompt, gold, "choice"
    if benchmark == "gpqa_diamond":
        import random
        question = str(row["Question"])
        answers = [
            (str(row["Correct Answer"]), True),
            (str(row["Incorrect Answer 1"]), False),
            (str(row["Incorrect Answer 2"]), False),
            (str(row["Incorrect Answer 3"]), False),
        ]
        random.Random("forge-gpqa-" + question).shuffle(answers)
        labels = ["A", "B", "C", "D"]
        options = "\n".join(label + ". " + answer for label, (answer, _) in zip(labels, answers))
        gold = labels[next(index for index, (_, correct) in enumerate(answers) if correct)]
        prompt = "Answer this graduate-level science question. Return only the letter of the best answer.\n\nQuestion: " + question + "\n" + options + "\nAnswer:"
        return prompt, gold, "choice"
    prompt = "Solve the math problem. Show enough work to reach an answer, then end with '#### ' followed by the final answer.\n\n" + str(row["question"])
    match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", str(row["answer"]))
    if not match:
        raise ValueError("GSM8K example is missing its expected final answer.")
    return prompt, match.group(1).replace(",", ""), "number"

def normalize_choice(text: str) -> str:
    stripped = text.strip().upper()
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if lines:
        match = re.fullmatch(r"(?:ANSWER\s*[:=-]?\s*)?[\[(]?([A-D])[\])]?[.!]?$", lines[-1])
        if match:
            return match.group(1)
    matches = re.findall(r"\b(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:|=)?\s*([A-D])\b", stripped)
    if matches:
        return matches[-1]
    matches = re.findall(r"\b([A-D])\b", stripped)
    return matches[-1] if matches else ""

def normalize_number(text: str) -> str:
    marked = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", marked.group(1) if marked else text)
    return matches[-1].replace(",", "") if matches else ""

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

def main() -> int:
    request = json.load(sys.stdin)
    benchmark = request["benchmark"]
    if benchmark not in BENCHMARKS:
        raise ValueError("Unsupported benchmark.")
    if benchmark.startswith("swebench_"):
        return run_swebench(request)
    info = BENCHMARKS[benchmark]
    examples = load_examples(benchmark, int(request["max_samples"]))
    total = len(examples)
    runtime = request["runtime"]
    model = tokenizer = sampler = None
    if runtime == "mlx":
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
        model, tokenizer = load(request["model"], adapter_path=request.get("adapter_path") or None)
        sampler = make_sampler(0.0)
    endpoint = request.get("endpoint") or ""
    parsed = urllib.parse.urlparse(endpoint)
    if runtime == "openai_compatible" and (parsed.scheme not in {"http", "https"} or not parsed.netloc):
        raise ValueError("The saved cloud inference endpoint is invalid.")
    base = endpoint.rstrip("/")
    if base and not base.endswith("/v1"):
        base += "/v1"
    correct = 0
    start = time.monotonic()
    for index, row in enumerate(examples, 1):
        prompt, expected, answer_type = prepare_example(benchmark, row)
        if runtime == "mlx":
            if getattr(tokenizer, "chat_template", None):
                formatted = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            else:
                formatted = "User: " + prompt + "\n\nAssistant:"
            from mlx_lm import generate
            output = generate(model, tokenizer, prompt=formatted, max_tokens=192 if benchmark == "gsm8k" else 12, sampler=sampler, verbose=False)
        else:
            payload = {"model": request["model"], "messages": [{"role": "user", "content": prompt}], "max_tokens": 192 if benchmark == "gsm8k" else 12, "temperature": 0}
            headers = {"Content-Type": "application/json"}
            if request.get("api_key"):
                headers["Authorization"] = "Bearer " + request["api_key"]
            http_request = urllib.request.Request(base + "/chat/completions", data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            try:
                with urllib.request.urlopen(http_request, timeout=300) as response:
                    data = json.loads(response.read())
                output = data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as exc:
                raise RuntimeError("Cloud inference returned HTTP " + str(exc.code) + ". Check the endpoint, model, or key.") from exc
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
                raise RuntimeError("Cloud inference request failed: " + str(exc)) from exc
        prediction = normalize_choice(str(output)) if answer_type == "choice" else normalize_number(str(output))
        if prediction == expected:
            correct += 1
        if index == 1 or index % 5 == 0 or index == total:
            elapsed = time.monotonic() - start
            print("Iter " + str(index) + "/" + str(total) + " · accuracy " + str(round(100 * correct / index, 2)) + "%", flush=True)
    result = {
        "benchmark": benchmark,
        "name": info["name"],
        "dataset": info["dataset"],
        "split": info["split"],
        "metric": info["metric"],
        "score": round(100 * correct / total, 2) if total else 0,
        "correct": correct,
        "total": total,
        "requested_samples": int(request["max_samples"]),
        "seed": 42,
        "runtime": runtime,
        "model": request["model"],
        "duration_seconds": round(time.monotonic() - start, 1),
    }
    output_path = Path(request["output"])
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

#!/usr/bin/env python3
"""Streaming local chat worker (MLX or Transformers) used by Forge's API.

Runs in its own process so a crash or out-of-memory error cannot take the server down.
Reads a JSON request on stdin and prints one JSON line per token chunk:
{"delta": "<next text>"}, then a final {"done": true} line.
The Forge server forwards these lines as server-sent events.
"""
import json
import sys

request = json.load(sys.stdin)
runtime = request.get("runtime", "mlx")
messages = []
if request.get("system"):
    messages.append({"role": "system", "content": request["system"]})
for item in request.get("history", [])[-40:]:
    if isinstance(item, dict) and item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str):
        content = item["content"].strip()
        if content:
            messages.append({"role": item["role"], "content": content[:20000]})
messages.append({"role": "user", "content": request["message"]})
max_tokens = int(request.get("max_tokens", 512))
temperature = float(request.get("temperature", 0.7))
top_p = float(request.get("top_p", 0.9))
repetition_penalty = float(request.get("repetition_penalty", 1.0))

if request.get("image"):
    if runtime == "transformers":
        from engines import transformers_vision_generate_stream

        for delta in transformers_vision_generate_stream(
            request["model"], request.get("adapter_path") or None, messages, request["image"],
            max_tokens=max_tokens, temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
            reasoning_effort=request.get("reasoning_effort", "auto"),
        ):
            print(json.dumps({"delta": delta}, ensure_ascii=False), flush=True)
    elif runtime == "mlx":
        from vision_local import mlx_vision_stream

        for delta in mlx_vision_stream(
            request["model"], request.get("adapter_path") or None, messages, request["image"],
            max_tokens, temperature, top_p,
        ):
            print(json.dumps({"delta": delta}, ensure_ascii=False), flush=True)
    else:
        raise SystemExit("Unsupported local runtime: " + runtime)
elif runtime == "transformers":
    from engines import transformers_generate_stream

    for delta in transformers_generate_stream(
        request["model"], request.get("adapter_path") or None, messages,
        max_tokens=max_tokens, temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
        reasoning_effort=request.get("reasoning_effort", "auto"),
    ):
        print(json.dumps({"delta": delta}, ensure_ascii=False), flush=True)
elif runtime == "mlx":
    # stream_generate yields one response per token batch. (mlx_lm.generate
    # returns a finished string and has no stream option, so it cannot stream.)
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    model, tokenizer = load(request["model"], adapter_path=request.get("adapter_path") or None)
    from reasoning import format_chat_prompt
    prompt, reasoning_control = format_chat_prompt(tokenizer, messages, request.get("reasoning_effort", "auto"))
    for response in stream_generate(
        model,
        tokenizer,
        prompt,
        max_tokens=max_tokens,
        sampler=make_sampler(temperature, top_p=top_p),
        logits_processors=make_logits_processors(repetition_penalty=repetition_penalty if repetition_penalty > 1.0 else None),
    ):
        text = getattr(response, "text", "") or ""
        if text:
            print(json.dumps({"delta": text}, ensure_ascii=False), flush=True)
else:
    raise SystemExit("Unsupported local runtime: " + runtime)

print(json.dumps({"done": True, "reasoning_control": locals().get("reasoning_control")}, ensure_ascii=False), flush=True)

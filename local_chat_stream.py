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
    ):
        print(json.dumps({"delta": delta}, ensure_ascii=False), flush=True)
elif runtime == "mlx":
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    model, tokenizer = load(request["model"], adapter_path=request.get("adapter_path") or None)
    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = "\n\n".join(item["role"].capitalize() + ": " + item["content"] for item in messages) + "\n\nAssistant:"
    for chunk in generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=make_sampler(temperature, top_p=top_p),
        logits_processors=make_logits_processors(repetition_penalty=repetition_penalty if repetition_penalty > 1.0 else None),
        stream=True,
        verbose=False,
    ):
        text = getattr(chunk, "text", "") or ""
        if text:
            print(json.dumps({"delta": text}, ensure_ascii=False), flush=True)
else:
    raise SystemExit("Unsupported local runtime: " + runtime)

print(json.dumps({"done": True}, ensure_ascii=False), flush=True)

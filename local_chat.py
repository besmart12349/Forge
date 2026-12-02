#!/usr/bin/env python3
"""One-shot local chat worker (MLX or Transformers) used by Forge's API.

Runs in its own process so a crash or out-of-memory error cannot take the server down.
Reads a JSON request on stdin and prints one JSON line with the response.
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
        from engines import transformers_vision_generate

        response = transformers_vision_generate(
            request["model"], request.get("adapter_path") or None, messages, request["image"],
            max_tokens=max_tokens, temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
            reasoning_effort=request.get("reasoning_effort", "auto"),
        )
    elif runtime == "mlx":
        from vision_local import mlx_vision_generate

        response = mlx_vision_generate(
            request["model"], request.get("adapter_path") or None, messages, request["image"],
            max_tokens, temperature, top_p,
        )
    else:
        raise SystemExit("Unsupported local runtime: " + runtime)
elif runtime == "transformers":
    from engines import transformers_generate

    response = transformers_generate(
        request["model"], request.get("adapter_path") or None, messages,
        max_tokens=max_tokens, temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
        reasoning_effort=request.get("reasoning_effort", "auto"),
    )
elif runtime == "mlx":
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    model, tokenizer = load(request["model"], adapter_path=request.get("adapter_path") or None)
    from reasoning import format_chat_prompt
    prompt, reasoning_control = format_chat_prompt(tokenizer, messages, request.get("reasoning_effort", "auto"))
    response = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=make_sampler(temperature, top_p=top_p),
        logits_processors=make_logits_processors(repetition_penalty=repetition_penalty if repetition_penalty > 1.0 else None),
        verbose=False,
    )
else:
    raise SystemExit("Unsupported local runtime: " + runtime)

print(json.dumps({"response": response or "", "model": request["model"], "runtime": runtime,
                   **({"reasoning_control": reasoning_control} if runtime == "mlx" and not request.get("image") else {})}, ensure_ascii=False))

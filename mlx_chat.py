#!/usr/bin/env python3
"""One-shot MLX chat worker used by Forge's local API."""
import json, sys
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler

request = json.load(sys.stdin)
model, tokenizer = load(
    request["model"],
    adapter_path=request.get("adapter_path") or None,
)
messages = []
if request.get("system"):
    messages.append({"role": "system", "content": request["system"]})
messages.append({"role": "user", "content": request["message"]})
if getattr(tokenizer, "chat_template", None):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
else:
    prompt = "\n\n".join(
        item["role"].capitalize() + ": " + item["content"] for item in messages
    ) + "\n\nAssistant:"
response = generate(
    model,
    tokenizer,
    prompt=prompt,
    max_tokens=int(request.get("max_tokens", 512)),
    sampler=make_sampler(
        float(request.get("temperature", 0.7)),
        top_p=float(request.get("top_p", 0.9)),
    ),
    logits_processors=make_logits_processors(
        repetition_penalty=(
            float(request.get("repetition_penalty", 1.0))
            if float(request.get("repetition_penalty", 1.0)) > 1.0
            else None
        )
    ),
    verbose=False,
)
print(json.dumps({"response": response or "", "model": request["model"]}, ensure_ascii=False))


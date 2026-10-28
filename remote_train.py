#!/usr/bin/env python3
"""Simple CUDA LoRA worker for Forge remote SSH GPU hosts.

Install remotely with:
  pip install torch transformers datasets peft accelerate
"""
import argparse, json, pathlib, torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, DataCollatorForLanguageModeling

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--data", required=True)
p.add_argument("--output-dir", required=True)
p.add_argument("--iters", type=int, required=True)
p.add_argument("--learning-rate", type=float, required=True)
p.add_argument("--batch-size", type=int, required=True)
p.add_argument("--resume-adapter")
p.add_argument("--save-every", type=int, default=None)
p.add_argument("--seed", type=int, default=None)
p.add_argument("--max-seq-length", type=int, default=2048)
p.add_argument("--vision", action="store_true", help="Vision-language training: rows have messages plus an images list")
a = p.parse_args()
if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU is visible on this remote worker.")
rows = [json.loads(line) for line in pathlib.Path(a.data).read_text(encoding="utf-8").splitlines() if line.strip()]
if a.vision:
    # Vision-language training (Qwen2-VL / Qwen2.5-VL style via Transformers).
    # Rows are Forge-normalized: messages (text only) plus an images list of
    # paths relative to the data file. Loss is on the full sequence, not
    # response-only: masking prompt tokens around image tokens is model-
    # specific, and full-sequence loss avoids silently training on nothing.
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(a.model, use_fast=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    data_dir = pathlib.Path(a.data).parent
    def render_vision(row):
        messages = row.get("messages", [])
        if getattr(processor, "chat_template", None):
            try:
                text = processor.apply_chat_template(messages, tokenize=False)
            except (ValueError, TypeError, KeyError):
                text = "\n".join(str(m.get("role", "user")) + ": " + str(m.get("content", "")) for m in messages)
        else:
            text = "\n".join(str(m.get("role", "user")) + ": " + str(m.get("content", "")) for m in messages)
        images = []
        for ref in row.get("images", []):
            path = pathlib.Path(ref)
            if not path.is_absolute():
                path = data_dir / path
            images.append(Image.open(path).convert("RGB"))
        encoded = processor(text=text, images=images if images else None, return_tensors="pt", truncation=True, max_length=a.max_seq_length)
        item = {k: v[0] for k, v in encoded.items()}
        item["labels"] = item["input_ids"].clone()
        return item
    features = [render_vision(row) for row in rows]
    def vision_collator(batch):
        max_len = max(len(f["input_ids"]) for f in batch)
        pad_id = tokenizer.pad_token_id or 0
        input_ids, labels, attention = [], [], []
        for f in batch:
            ids = f["input_ids"].tolist()
            pad = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            labels.append(f["labels"].tolist() + [-100] * pad)
            attention.append(f.get("attention_mask", torch.ones(len(ids), dtype=torch.long)).tolist() + [0] * pad)
        out = {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(attention)}
        if any("pixel_values" in f for f in batch):
            out["pixel_values"] = torch.stack([f["pixel_values"] for f in batch if "pixel_values" in f])
        if any("image_grid_thw" in f for f in batch):
            out["image_grid_thw"] = torch.stack([f["image_grid_thw"] for f in batch if "image_grid_thw" in f])
        return out
    # Vision training runs here and exits; the text pipeline below is non-vision only.
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    vmodel = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=dtype, device_map="auto")
    if a.resume_adapter:
        vmodel = PeftModel.from_pretrained(vmodel, a.resume_adapter, is_trainable=True)
    else:
        vconfig = LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear")
        vmodel = get_peft_model(vmodel, vconfig)
    vmodel.enable_input_require_grads()
    if a.seed is not None:
        torch.manual_seed(a.seed)
    vargs = TrainingArguments(
        output_dir=a.output_dir, max_steps=a.iters, per_device_train_batch_size=a.batch_size,
        learning_rate=a.learning_rate, logging_steps=1, save_strategy="steps",
        save_steps=a.save_every or max(1, min(100, a.iters)), save_total_limit=2, report_to="none",
        seed=a.seed if a.seed is not None else 42,
        bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
        gradient_accumulation_steps=1, remove_unused_columns=False,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    class ForgeVisionLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                print("Iter " + str(state.global_step) + "/" + str(a.iters) + " loss=" + str(round(float(logs["loss"]), 4)), flush=True)
    vtrainer = Trainer(model=vmodel, args=vargs, train_dataset=features, callbacks=[ForgeVisionLog()], data_collator=vision_collator)
    vtrainer.train()
    vtrainer.save_model(a.output_dir)
    processor.save_pretrained(a.output_dir)
    print("Forge adapter saved to " + a.output_dir, flush=True)
    raise SystemExit(0)
else:
    tokenizer = AutoTokenizer.from_pretrained(a.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
def render(row):
    if isinstance(row.get("messages"), list):
        # Some Hugging Face tokenizers ship without a chat template, and some
        # expose a template that still raises ValueError when rendered. Neither
        # should abort a training run: use the model's template when valid and
        # fall back to a simple role-prefixed text format otherwise.
        if getattr(tokenizer, "chat_template", None):
            try:
                return tokenizer.apply_chat_template(row["messages"], tokenize=False)
            except (ValueError, TypeError, KeyError) as exc:
                print(
                    "Warning: tokenizer chat template could not be applied; "
                    "using role-prefixed text instead (" + str(exc).splitlines()[0] + ")",
                    flush=True,
                )
        return "\n".join(
            str(m.get("role", "user")) + ": " + str(m.get("content", ""))
            for m in row["messages"]
        )
    if "prompt" in row and "completion" in row:
        return str(row["prompt"]) + "\n" + str(row["completion"])
    return str(row.get("text", ""))
texts = [render(row) for row in rows]
dataset = Dataset.from_dict({"text": texts})
def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=a.max_seq_length)
dataset = dataset.map(tokenize, batched=True, remove_columns=["text"])
bf16 = torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if bf16 else torch.float16
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, device_map="auto")
if a.resume_adapter:
    model = PeftModel.from_pretrained(model, a.resume_adapter, is_trainable=True)
else:
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear")
    model = get_peft_model(model, config)
# Gradient checkpointing with frozen embeddings otherwise yields no gradients through LoRA layers.
model.enable_input_require_grads()
if a.seed is not None:
    torch.manual_seed(a.seed)
args = TrainingArguments(
    output_dir=a.output_dir, max_steps=a.iters, per_device_train_batch_size=a.batch_size,
    learning_rate=a.learning_rate, logging_steps=1, save_strategy="steps",
    save_steps=a.save_every or max(1, min(100, a.iters)), save_total_limit=2, report_to="none",
    seed=a.seed if a.seed is not None else 42,
    bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
    gradient_accumulation_steps=1, remove_unused_columns=False,
    gradient_checkpointing_kwargs={"use_reentrant": False},
)
class ForgeLog(TrainerCallback):
    """Print lines the Forge server parses for step and loss (Trainer's dict logs are not parseable)."""
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            print("Iter " + str(state.global_step) + "/" + str(a.iters) + " loss=" + str(round(float(logs["loss"]), 4)), flush=True)

trainer = Trainer(model=model, args=args, train_dataset=dataset, callbacks=[ForgeLog()],
                  data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False))
trainer.train()
trainer.save_model(a.output_dir)
tokenizer.save_pretrained(a.output_dir)
print("Forge adapter saved to " + a.output_dir, flush=True)


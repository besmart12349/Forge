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
a = p.parse_args()
if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU is visible on this remote worker.")
rows = [json.loads(line) for line in pathlib.Path(a.data).read_text(encoding="utf-8").splitlines() if line.strip()]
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


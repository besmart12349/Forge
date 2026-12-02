#!/usr/bin/env python3
"""LoRA worker for Forge's SSH CUDA target (text SFT and vision-language SFT).

Copied to the remote host by the Forge server with train.jsonl. Install the
remote dependencies once:
  pip install torch transformers datasets peft accelerate pillow

Training data rules (matching the local MLX path):
  * chat rows (messages): the model's chat template, rendered as text. The
    template already writes the beginning-of-sequence token, so it is not
    added a second time.
  * prompt/completion rows: prompt + completion, with an end-of-sequence token
    appended so the model learns where answers stop.
  * text rows: the text, with an end-of-sequence token appended.
  * labels are masked only where the batch is padded. The real end-of-sequence
    token stays in the loss (masking every EOS would teach the model never to stop).
  * vision rows: processor output per example; pixel tensors are concatenated
    across the batch, which matches how image-text processors lay them out.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROW_TEXT_FIELDS = ("text",)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--vision", action="store_true", help="Vision-language training: rows have messages plus an images list")
    return p.parse_args(argv)


def read_rows(path: str) -> list[dict]:
    rows = []
    for number, line in enumerate(pathlib.Path(path).read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit("Invalid JSON on line " + str(number) + " of " + path + ": " + str(exc))
    if not rows:
        raise SystemExit("The training file has no examples.")
    return rows


def render_chat(tokenizer, messages: list[dict]) -> str:
    """Render chat with its native template; never silently drop structured reasoning."""
    template = getattr(tokenizer, "chat_template", None)
    template_source = "\n".join(str(value) for value in template.values() if value) if isinstance(template, dict) else str(template or "")
    structured_reasoning = any(
        isinstance(message, dict)
        and str(message.get("role", "")).lower() == "assistant"
        and any(isinstance(message.get(key), str) and message[key].strip()
                for key in ("reasoning_content", "analysis", "reasoning", "thinking"))
        for message in messages
    )
    renders_reasoning = any(field in template_source for field in ("reasoning_content", "thinking", "analysis", "reasoning"))
    if structured_reasoning and not renders_reasoning:
        raise ValueError(
            "This model's chat template does not declare a structured reasoning field. "
            "Forge refused to train rather than silently discard reasoning_content/analysis. "
            "Use a compatible tokenizer template or provide the model-native reasoning tokens in assistant content."
        )
    if template:
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False)
        except (ValueError, TypeError, KeyError) as exc:
            if structured_reasoning:
                raise ValueError(
                    "The model chat template could not render structured reasoning; Forge stopped to avoid dropping it: "
                    + str(exc).splitlines()[0]
                ) from exc
            print("Warning: tokenizer chat template could not be applied; using role-prefixed text instead (" + str(exc).splitlines()[0] + ")", flush=True)
    if structured_reasoning:
        raise ValueError(
            "Structured reasoning data requires a model tokenizer chat template. "
            "Forge refused to flatten or discard the reasoning fields."
        )
    return "\n".join(str(m.get("role", "user")) + ": " + str(m.get("content", "")) for m in messages)


def encode_text_row(tokenizer, row: dict, max_length: int) -> list[int]:
    """Token ids for one text-style row, with the correct special-token handling."""
    eos = tokenizer.eos_token or ""
    if isinstance(row.get("messages"), list):
        # The chat template already contains its own BOS/EOS handling, so do not add special tokens again.
        text = render_chat(tokenizer, row["messages"])
        ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
        return ids
    if "prompt" in row and "completion" in row:
        text = str(row["prompt"]) + str(row["completion"]) + eos
    else:
        text = str(row.get(ROW_TEXT_FIELDS[0], "")) + eos
    return tokenizer(text, truncation=True, max_length=max_length)["input_ids"]


def pad_batch(sequences: list[list[int]], pad_id: int) -> tuple:
    """Right-pad token sequences. Returns (input_ids, attention_mask, labels) as nested lists.

    Labels are -100 only at padding positions, so real tokens (including the
    end-of-sequence token) receive loss.
    """
    longest = max(len(s) for s in sequences)
    input_ids, attention, labels = [], [], []
    for seq in sequences:
        pad = longest - len(seq)
        input_ids.append(list(seq) + [pad_id] * pad)
        attention.append([1] * len(seq) + [0] * pad)
        labels.append(list(seq) + [-100] * pad)
    return input_ids, attention, labels


def build_text_dataset(tokenizer, rows: list[dict], max_seq_length: int):
    from datasets import Dataset

    encoded = [encode_text_row(tokenizer, row, max_seq_length) for row in rows]
    encoded = [ids for ids in encoded if ids]
    if not encoded:
        raise SystemExit("No training row produced any tokens. Check the dataset and tokenizer.")
    return Dataset.from_dict({"input_ids": encoded})


def make_text_collator(tokenizer):
    import torch

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    def collate(batch):
        input_ids, attention, labels = pad_batch([item["input_ids"] for item in batch], pad_id)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def build_vision_features(processor, rows: list[dict], data_dir: pathlib.Path, max_seq_length: int) -> list[dict]:
    from PIL import Image

    tokenizer = processor.tokenizer
    features = []
    for row in rows:
        messages = row.get("messages", [])
        text = render_chat(processor, messages) if getattr(processor, "chat_template", None) else render_chat(tokenizer, messages)
        images = []
        for ref in row.get("images", []):
            path = pathlib.Path(ref)
            if not path.is_absolute():
                path = data_dir / path
            images.append(Image.open(path).convert("RGB"))
        encoded = processor(text=text, images=images or None, return_tensors="pt", truncation=True, max_length=max_seq_length)
        item = {}
        for key, value in encoded.items():
            # Token-level tensors have a batch dimension of 1; pixel tensors are already laid out per image.
            item[key] = value[0] if key in ("input_ids", "attention_mask") else value
        item["labels"] = item["input_ids"].clone()
        features.append(item)
    return features


def make_vision_collator(tokenizer):
    import torch

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    def collate(batch):
        input_ids, attention, labels = pad_batch([f["input_ids"].tolist() for f in batch], pad_id)
        out = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        # Concatenate along dim 0 so a flattened patch layout (Qwen-VL style) and a
        # per-image batch layout (LLaVA style) both come out as the model expects.
        for key in ("pixel_values", "image_grid_thw"):
            values = [f[key] for f in batch if key in f]
            if values:
                out[key] = torch.cat(values, dim=0)
        return out

    return collate


def lora_config(args: argparse.Namespace):
    from peft import LoraConfig, TaskType

    return LoraConfig(task_type=TaskType.CAUSAL_LM, r=args.lora_rank, lora_alpha=args.lora_alpha,
                      lora_dropout=args.lora_dropout, target_modules="all-linear")


class ForgeLog:
    """Print parseable step, loss, and cumulative token progress for the Forge server."""

    def __init__(self, total: int):
        from transformers import TrainerCallback

        self.total = total
        outer = self

        class _Callback(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and "loss" in logs:
                    line = "Iter " + str(state.global_step) + "/" + str(outer.total) + " loss=" + str(round(float(logs["loss"]), 4))
                    tokens = getattr(state, "num_input_tokens_seen", None)
                    if isinstance(tokens, int) and tokens > 0:
                        line += " Trained Tokens " + str(tokens)
                    print(line, flush=True)

        self.callback = _Callback()


def parameter_counts(model) -> tuple[int, int]:
    """(total parameters, trainable parameters) of a loaded model.

    Total counts every parameter object once, including frozen base
    weights; trainable counts only parameters with gradients enabled,
    which after PEFT wrapping are the adapter parameters.
    """
    total = 0
    trainable = 0
    for param in model.parameters():
        count = int(param.numel())
        total += count
        if getattr(param, "requires_grad", False):
            trainable += count
    return total, trainable


def write_parameter_count(output_dir: str, base_parameters: int, adapter_parameters: int) -> dict:
    """Record the exact parameter counts next to the saved adapter.

    The Forge server copies the whole adapter folder back over SCP, so
    this file reaches the Mac with the adapter, and the server can report
    the base count without ever downloading the base weights. The counts
    are also printed as a FORGE_PARAMETER_COUNT line so they appear in
    the run log. A failure to write the file must never fail training.
    """
    counts = {
        "base_parameters": int(base_parameters),
        "adapter_parameters": int(adapter_parameters),
        "total_parameters": int(base_parameters) + int(adapter_parameters),
        "source": "remote worker (transformers/PEFT parameter count)",
    }
    try:
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
        (pathlib.Path(output_dir) / "parameter_count.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    except OSError as exc:
        print("Warning: could not write parameter_count.json: " + str(exc), flush=True)
    print("FORGE_PARAMETER_COUNT " + json.dumps(counts), flush=True)
    return counts


def training_arguments(args: argparse.Namespace, bf16: bool):
    import inspect
    from transformers import TrainingArguments

    checkpoint_dir = args.output_dir.rstrip("/") + "-checkpoints"
    token_count_option = {}
    if "include_num_input_tokens_seen" in inspect.signature(TrainingArguments).parameters:
        token_count_option["include_num_input_tokens_seen"] = "non_padding"
    return TrainingArguments(
        output_dir=checkpoint_dir, max_steps=args.iters, per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate, logging_steps=1, save_strategy="steps",
        save_steps=args.save_every or max(1, min(100, args.iters)), save_total_limit=2, report_to="none",
        seed=args.seed if args.seed is not None else 42,
        bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
        gradient_accumulation_steps=1, remove_unused_columns=False,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        **token_count_option,
    )


def train_text(args: argparse.Namespace, dtype, bf16: bool) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = build_text_dataset(tokenizer, read_rows(args.data), args.max_seq_length)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    base_parameters, _ = parameter_counts(model)
    model = wrap_lora(model, args)
    _, adapter_parameters = parameter_counts(model)
    training = training_arguments(args, bf16)
    log = ForgeLog(args.iters)
    trainer = Trainer(model=model, args=training, train_dataset=dataset, callbacks=[log.callback], data_collator=make_text_collator(tokenizer))
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    write_parameter_count(args.output_dir, base_parameters, adapter_parameters)
    print("Forge adapter saved to " + args.output_dir, flush=True)


def train_vision(args: argparse.Namespace, dtype, bf16: bool) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer

    processor = AutoProcessor.from_pretrained(args.model, use_fast=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    data_dir = pathlib.Path(args.data).parent
    features = build_vision_features(processor, read_rows(args.data), data_dir, args.max_seq_length)
    model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    base_parameters, _ = parameter_counts(model)
    model = wrap_lora(model, args)
    _, adapter_parameters = parameter_counts(model)
    training = training_arguments(args, bf16)
    log = ForgeLog(args.iters)
    trainer = Trainer(model=model, args=training, train_dataset=features, callbacks=[log.callback], data_collator=make_vision_collator(tokenizer))
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    write_parameter_count(args.output_dir, base_parameters, adapter_parameters)
    print("Forge adapter saved to " + args.output_dir, flush=True)


def wrap_lora(model, args: argparse.Namespace):
    """Attach a new LoRA adapter, or continue training the one at --resume-adapter."""
    from peft import PeftModel, get_peft_model

    if args.resume_adapter:
        model = PeftModel.from_pretrained(model, args.resume_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, lora_config(args))
    # Gradient checkpointing with frozen embeddings otherwise yields no gradients through LoRA layers.
    model.enable_input_require_grads()
    return model


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU is visible on this remote worker.")
    if args.seed is not None:
        torch.manual_seed(args.seed)
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    if args.vision:
        train_vision(args, dtype, bf16)
    else:
        train_text(args, dtype, bf16)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Forge MoE Builder

The builder converts local, unquantized Hugging Face Llama or Mistral
safetensors checkpoints into a Hugging Face Mixtral-style sparse-expert
checkpoint.

## Initialization modes

- **Partition dense FFN:** divides each source FFN's intermediate neurons among
  all experts. This approximately preserves total parameter count and storage,
  but only the selected experts execute for each token. It changes the dense
  function and requires continued pretraining or fine-tuning to recover quality.
- **Replicate full FFN:** copies each source FFN into every expert. The experts
  begin identically, so the converted model initially approximates the source
  dense function. Total parameters and storage grow substantially; routing and
  expert specialization still require training.

The router is initialized with small deterministic random weights. Conversion
does not train expert specialization, does not quantize the result, and does
not automatically export MLX or GGUF formats.

## Current scope

- Supported source architectures: standard Hugging Face Llama and Mistral.
- Required weights: unquantized .safetensors checkpoint shards. BF16 checkpoints also require PyTorch; FP16/FP32 checkpoints use the NumPy backend.
- Unsupported: quantized checkpoints, .bin checkpoints, custom remote-code
  architectures, and source FFNs with projection biases.
- Output: a standard Hugging Face Mixtral-compatible model folder in
  forge-data/models/.

Download the source checkpoint in Forge before inspecting it. After conversion,
review the model config and run continued training/evaluation before relying on
the resulting model.

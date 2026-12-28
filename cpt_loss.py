"""Memory-lean loss for continued pretraining (CPT) on MLX.

mlx-lm's default loss runs the whole model, producing a full logits tensor of
shape [batch, seq, vocab], and then takes cross-entropy over it. Qwen-family
models have 150k to 250k vocabulary entries, so that tensor, its softmax, and
its gradient dominate peak memory. Gradient checkpointing only recomputes the
transformer blocks; it never touches the logits.

This loss computes the same quantity from the final hidden states in token
chunks. Each chunk's logits are produced, reduced to a loss sum, and recomputed
during the backward pass (mx.checkpoint), so only one chunk of logits is alive
at a time. The approach follows Unsloth's chunked cross-entropy kernels, which
are written in Triton for CUDA and cannot run on Metal, so this is a rewrite of
the algorithm in MLX rather than a port of their kernels.

Only families on the allowlist (see PLAIN_HEAD_TYPES and TRANSFORM_HEAD_TYPES) are
handled, and each family's output transform (soft-capping, logit scale, logit divisor)
is applied per chunk. Quantized or biased heads and unknown layouts are rejected. The CPT entry point stops the run rather
than silently falling back to the full-logits loss and risking a memory spike.
"""

import os

import mlx.core as mx
import mlx.nn as nn

DEFAULT_CHUNK_TOKENS = 64
_announced = False


def chunk_tokens_from_env() -> int:
    raw = os.environ.get("FORGE_CPT_LOSS_CHUNK", "").strip()
    try:
        value = int(raw) if raw else DEFAULT_CHUNK_TOKENS
    except ValueError:
        value = DEFAULT_CHUNK_TOKENS
    return max(8, min(value, 4096))


# Families whose output is exactly a linear projection of the final hidden states (verified
# against mlx-lm's model code). Only these use the chunked loss.
PLAIN_HEAD_TYPES = {"llama", "qwen2", "qwen3", "phi3", "gemma3_text"}
# Families that apply an output transform after the projection. The transform is applied
# inside each chunk so the loss matches mlx-lm.
TRANSFORM_HEAD_TYPES = {"gemma2", "cohere", "cohere2", "granite"}
# Of those, these always project through the embedding matrix (mlx-lm uses as_linear unconditionally).
ALWAYS_TIED_TYPES = {"gemma2", "cohere", "cohere2"}


def _output_transform(kind, args):
    """Return the post-projection logit transform for a model family, or None if unsupported."""
    if kind in PLAIN_HEAD_TYPES:
        return lambda logits: logits
    if kind == "gemma2":
        cap = float(args.final_logit_softcapping)
        return lambda logits: mx.tanh(logits / cap) * cap
    if kind in ("cohere", "cohere2"):
        scale = float(args.logit_scale)
        return lambda logits: logits * scale
    if kind == "granite":
        divisor = float(args.logits_scaling)
        return lambda logits: logits / divisor
    return None


def head_and_backbone(model):
    """Return (backbone, head_weight, logit_transform) for a supported LM head, else None.

    Handles the common mlx-lm layouts: a text model with `.model` and either
    a tied `embed_tokens` or an untied `lm_head`; multimodal wrappers expose
    the text model as `language_model`. Unlisted families return None so CPT
    stops instead of optimizing a different objective.
    """
    text = getattr(model, "language_model", model)
    backbone = getattr(text, "model", None)
    args = getattr(text, "args", None)
    if backbone is None or args is None:
        return None
    kind = getattr(text, "model_type", None) or getattr(args, "model_type", None)
    transform = _output_transform(kind, args)
    if transform is None:
        return None
    tied = kind in ALWAYS_TIED_TYPES or getattr(args, "tie_word_embeddings", False)
    if tied:
        embed = getattr(backbone, "embed_tokens", None)
        if not isinstance(embed, nn.Embedding):
            return None
        return backbone, embed.weight, transform
    head = getattr(text, "lm_head", None)
    if not isinstance(head, nn.Linear) or getattr(head, "bias", None) is not None:
        return None
    if getattr(head, "weight", None) is None or len(head.weight.shape) != 2:
        return None
    return backbone, head.weight, transform


def _chunk_loss_fn(targets, mask, transform):
    """Checkpointed loss-sum for one chunk; only weight and hidden are differentiated.

    Token ids and the mask are closed over rather than passed as arguments:
    mx.checkpoint would otherwise try to differentiate the gather that reads
    the logits at the target ids.
    """

    @mx.checkpoint
    def chunk_loss_sum(weight, hidden):
        logits = transform((hidden @ weight.T).astype(mx.float32))
        ce = nn.losses.cross_entropy(logits, targets, reduction="none")
        return (ce * mask).sum()

    return chunk_loss_sum


def _raise_if_no_target_tokens(ntoks) -> None:
    """Raise for an all-masked batch when its count can be read; skip inside MLX transforms."""
    try:
        count = ntoks.item()
    except (ValueError, RuntimeError):
        return  # traced by an MLX transform: values are not available here
    if count <= 0:
        raise ValueError("Forge CPT batch contains no target tokens after the sequence mask.")


def chunked_cpt_loss(model, batch, lengths, chunk_tokens=None):
    """Drop-in replacement for mlx_lm.tuner.trainer.default_loss.

    Returns (mean loss over counted tokens, token count), the same contract as
    the default loss, so mlx-lm's training and evaluation loops are unchanged.
    """
    global _announced
    parts = head_and_backbone(model)
    if parts is None:
        raise RuntimeError(
            "Forge CPT cannot use its memory-efficient chunked loss with this model's LM-head layout. "
            "Training stopped to avoid allocating the full sequence-by-vocabulary logits tensor."
        )
    if not _announced:
        print(f"Forge: chunked CPT loss enabled ({chunk_tokens or chunk_tokens_from_env()} tokens per chunk).", flush=True)
        _announced = True

    backbone, weight, transform = parts
    chunk = max(1, int(chunk_tokens or chunk_tokens_from_env()))
    if len(batch.shape) != 2 or len(lengths.shape) != 2 or lengths.shape[1] != 2:
        raise ValueError("Forge CPT expects batch tokens [batch, sequence] and lengths [batch, 2].")
    if int(batch.shape[0]) != int(lengths.shape[0]):
        raise ValueError("Forge CPT batch and sequence-length metadata have different batch sizes.")
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    hidden = backbone(inputs)

    batch_size, seq_len, width = hidden.shape
    steps = mx.arange(1, seq_len + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])
    ntoks = mask.sum()
    # An all-masked batch would otherwise produce NaN loss and poison the optimizer state.
    # The denominator is clamped below, so NaN is impossible either way. The explicit
    # error is raised whenever values are concrete (eager calls); inside an MLX
    # transform (grad, compile) values cannot be read, so the check is skipped there.
    _raise_if_no_target_tokens(ntoks)

    rows = batch_size * seq_len
    flat_hidden = hidden.reshape(rows, width)
    flat_targets = targets.reshape(rows)
    flat_mask = mask.reshape(rows).astype(mx.float32)

    total = mx.array(0.0, dtype=mx.float32)
    for start in range(0, rows, chunk):
        end = min(start + chunk, rows)
        chunk_loss = _chunk_loss_fn(flat_targets[start:end], flat_mask[start:end], transform)
        total = total + chunk_loss(weight, flat_hidden[start:end])
    return total / mx.maximum(ntoks, 1), ntoks


# Set by cpt_train.py for --fine-tune-type full: unfreeze every tensor before training.
UNFREEZE_ALL = False


def install() -> bool:
    """Make mlx-lm's LoRA/full trainer use the chunked CPT loss by default.

    mlx-lm binds `train` by name inside mlx_lm.lora, so both the trainer module
    and the lora module are patched. A loss passed explicitly still wins.
    Returns False if this mlx-lm build lacks the names to patch. The CPT entry
    point treats that as a fatal compatibility error; it must not start with the
    standard full-logits loss because that can exceed the protected memory budget.
    """
    try:
        from mlx_lm import lora as lora_module
        from mlx_lm.tuner import trainer as trainer_module
    except ImportError as exc:
        print(f"Forge: chunked CPT loss unavailable ({exc}); CPT cannot start safely.", flush=True)
        return False
    original_train = getattr(trainer_module, "train", None)
    if original_train is None or not hasattr(lora_module, "train"):
        print("Forge: this mlx-lm version has no train() to patch; CPT cannot start safely.", flush=True)
        return False

    def train_with_chunked_loss(*args, **kwargs):
        kwargs.setdefault("loss", chunked_cpt_loss)
        model = args[0] if args else kwargs.get("model")
        if UNFREEZE_ALL and model is not None:
            # mlx-lm's full mode unfreezes only the transformer layers, leaving the embeddings,
            # final norm, and LM head frozen. A full run must update every weight.
            model.unfreeze()
        return original_train(*args, **kwargs)

    trainer_module.train = train_with_chunked_loss
    lora_module.train = train_with_chunked_loss
    return True

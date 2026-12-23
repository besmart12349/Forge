"""Strict entry point for local continued pretraining (CPT) on MLX.

Before training, every row is checked with the selected model tokenizer. If
Forge cannot prove that all rows fit the configured context window, training
stops rather than allowing mlx-lm to silently truncate source documents.
"""
import pathlib
import sys
import os

from cpt_memory import low_memory_profile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cpt_data import refit_jsonl  # noqa: E402
from cpt_loss import install  # noqa: E402


def fit_rows_to_context(argv: list[str]) -> None:
    """Token-exactly fit every train/validation row or fail the CPT run."""
    try:
        from mlx_lm import lora
        args = lora.build_parser().parse_args(argv)
    except SystemExit:
        raise
    except Exception as exc:
        raise RuntimeError(f"Forge CPT could not read training arguments: {exc}") from exc
    if not args.train or not args.data:
        raise RuntimeError("Forge CPT requires --train and --data.")
    files = [pathlib.Path(args.data) / name for name in ("train.jsonl", "valid.jsonl")]
    files = [path for path in files if path.exists()]
    if not (pathlib.Path(args.data) / "train.jsonl").exists():
        raise RuntimeError("Forge CPT could not find train.jsonl in the prepared run data.")
    try:
        from mlx_lm.utils import load_tokenizer
        # mlx-lm 0.25 needs a Path; newer releases resolve Hugging Face IDs in get_model_path.
        try:
            from mlx_lm.utils import get_model_path
            model_path = get_model_path(args.model)
        except ImportError:
            model_path = pathlib.Path(args.model)
        tokenizer = load_tokenizer(model_path)
    except Exception as exc:
        raise RuntimeError(
            f"Forge CPT cannot verify the selected model tokenizer; refusing to train "
            f"with possible silent truncation ({exc})."
        ) from exc
    budget = int(args.max_seq_length)
    if budget < 1:
        raise RuntimeError("Forge CPT context length must be at least one token.")
    for path in files:
        try:
            before, after = refit_jsonl(path, lambda text: len(tokenizer.encode(text)), budget)
        except Exception as exc:
            raise RuntimeError(
                f"Forge CPT could not safely prepare {path.name}; training was stopped: {exc}"
            ) from exc
        print(
            f"Forge CPT verified {path.name}: {before} source rows -> {after} token-safe rows "
            f"(max {budget} tokens per row).",
            flush=True,
        )


if __name__ == "__main__":
    sys.argv = [sys.argv[0], *low_memory_profile(sys.argv[1:])]
    os.environ.setdefault("FORGE_CPT_LOSS_CHUNK", "32")
    fit_rows_to_context(sys.argv[1:])
    if not install():
        raise RuntimeError(
            "Forge CPT's memory-efficient loss could not be installed for this mlx-lm version; "
            "training was stopped rather than unexpectedly allocating full vocabulary logits."
        )
    import cpt_loss
    flags = sys.argv[1:]
    if "--fine-tune-type" in flags and flags.index("--fine-tune-type") + 1 < len(flags):
        cpt_loss.UNFREEZE_ALL = flags[flags.index("--fine-tune-type") + 1] == "full"
    from mlx_lm import lora
    lora.main()

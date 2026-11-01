"""Forge's entry point for local continued pretraining (CPT) on MLX.

Runs mlx-lm's LoRA/full trainer, as `python -m mlx_lm lora` does, with two
safeguards for CPT:

1. Rows are re-checked with the model's tokenizer and split so none is
   silently truncated to the context window (cpt_data.py).
2. The chunked CPT loss (cpt_loss.py) replaces the full-logits loss.

Every safeguard fails soft: if it cannot be applied, the run continues with
mlx-lm's standard behaviour and says so in the log. Arguments are the same as
mlx_lm lora's.
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cpt_data import refit_jsonl  # noqa: E402
from cpt_loss import install  # noqa: E402


def fit_rows_to_context(argv: list[str]) -> None:
    """Split any CPT row the model's tokenizer counts above --max-seq-length."""
    try:
        from mlx_lm import lora
        args = lora.build_parser().parse_args(argv)
    except SystemExit:
        return  # argparse reports bad arguments itself when lora.main runs
    except Exception as exc:
        print(f"Forge: could not read the training arguments ({exc}); rows are used as prepared.", flush=True)
        return
    if not args.train or not args.data:
        return
    files = [pathlib.Path(args.data) / name for name in ("train.jsonl", "valid.jsonl")]
    files = [f for f in files if f.exists()]
    if not files:
        return
    try:
        from mlx_lm.utils import load_tokenizer
        tokenizer = load_tokenizer(args.model)
    except Exception as exc:
        print(f"Forge: could not load the tokenizer to check context length ({exc}); rows are used as prepared.", flush=True)
        return
    budget = int(args.max_seq_length)
    for path in files:
        try:
            before, after = refit_jsonl(path, lambda text: len(tokenizer.encode(text)), budget)
        except Exception as exc:
            print(f"Forge: could not check {path.name} against the context window ({exc}); rows are used as prepared.", flush=True)
            continue
        if after != before:
            print(f"Forge: split {path.name} from {before} to {after} rows to fit {budget} tokens.", flush=True)


if __name__ == "__main__":
    fit_rows_to_context(sys.argv[1:])
    install()
    from mlx_lm import lora
    lora.main()

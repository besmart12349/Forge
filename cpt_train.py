"""Forge's entry point for local continued pretraining (CPT) on MLX.

Runs mlx-lm's LoRA/full trainer exactly as `python -m mlx_lm lora` does, but
with the chunked CPT loss from cpt_loss.py, which avoids materialising the full
[batch, seq, vocab] logits tensor. Arguments are the same as mlx_lm lora's.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from cpt_loss import install  # noqa: E402

install()

from mlx_lm import lora  # noqa: E402

if __name__ == "__main__":
    lora.main()

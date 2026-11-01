"""Make CPT text rows fit the training context window before mlx-lm sees them.

mlx-lm does not split over-long examples. It truncates each one to the context
window and only prints a warning, so the tail of a document silently drops out
of training. Forge's server-side chunker estimates length in characters, and
that estimate is wrong for dense text such as code, CJK scripts or numbers.

These helpers re-check every row with the model's own tokenizer and split any
row that is still too long, so nothing is truncated.
"""

import json
import pathlib


def split_point(text: str) -> int:
    """Index near the middle of text, preferring a whitespace boundary."""
    middle = len(text) // 2
    before = text.rfind(" ", 0, middle)
    after = text.find(" ", middle)
    if before > 0 and (after < 0 or middle - before <= after - middle):
        return before
    if after > 0:
        return after
    return middle


def split_to_budget(text: str, count_tokens, budget: int) -> list[str]:
    """Split text into pieces that each encode to at most budget tokens.

    Halving at a whitespace boundary always shrinks the text, so the recursion
    terminates. Empty pieces are dropped.
    """
    text = text.strip()
    if not text:
        return []
    if count_tokens(text) <= budget or len(text) < 2:
        return [text]
    cut = split_point(text)
    if not 0 < cut < len(text):
        cut = len(text) // 2
    return (split_to_budget(text[:cut], count_tokens, budget)
            + split_to_budget(text[cut:], count_tokens, budget))


def refit_jsonl(path: pathlib.Path, count_tokens, budget: int) -> tuple[int, int]:
    """Rewrite a CPT text JSONL so every row fits budget tokens.

    Returns (rows_before, rows_after). The file is replaced atomically.
    """
    rows_before = 0
    out = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows_before += 1
            text = json.loads(line).get("text", "")
            for piece in split_to_budget(text, count_tokens, budget):
                out.append({"text": piece})
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return rows_before, len(out)

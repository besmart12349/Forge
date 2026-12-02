"""Token-exact CPT preparation. Never let mlx-lm silently truncate a document."""
import json
import os
import pathlib
import tempfile


def split_point(text: str) -> int:
    """Choose a whitespace boundary near the midpoint, or a hard midpoint."""
    middle = len(text) // 2
    before = max(text.rfind(" ", 0, middle), text.rfind("\n", 0, middle), text.rfind("\t", 0, middle))
    after_candidates = [p for p in (text.find(" ", middle), text.find("\n", middle), text.find("\t", middle)) if p >= 0]
    after = min(after_candidates, key=lambda p: p - middle) if after_candidates else -1
    if before > 0 and (after < 0 or middle - before <= after - middle):
        return before
    if after > 0:
        return after
    return middle


def split_to_budget(text: str, count_tokens, budget: int) -> list[str]:
    """Split text iteratively so every returned piece fits the exact token budget."""
    if budget < 1:
        raise ValueError("CPT context budget must be at least one token.")
    text = text.strip()
    if not text:
        return []
    pending = [text]
    pieces = []
    while pending:
        part = pending.pop()
        token_count = count_tokens(part)
        if token_count <= budget:
            pieces.append(part)
            continue
        if len(part) < 2:
            raise ValueError(
                f"A single-character CPT fragment exceeds the {budget}-token context budget."
            )
        cut = split_point(part)
        if not 0 < cut < len(part):
            cut = len(part) // 2
        left, right = part[:cut].strip(), part[cut:].strip()
        if not left or not right or (left == part and right == part):
            cut = len(part) // 2
            left, right = part[:cut].strip(), part[cut:].strip()
        # Stack is LIFO: push right first to retain document order.
        if right:
            pending.append(right)
        if left:
            pending.append(left)
    return pieces


def refit_jsonl(path: pathlib.Path, count_tokens, budget: int) -> tuple[int, int]:
    """Validate and atomically rewrite a CPT JSONL; return (rows_before, rows_after)."""
    if budget < 1:
        raise ValueError("CPT context budget must be at least one token.")
    rows_before = 0
    out = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            rows_before += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON ({exc.msg}).") from exc
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"{path.name}:{line_number}: CPT rows must contain a string 'text' field.")
            pieces = split_to_budget(row["text"], count_tokens, budget)
            if not pieces:
                raise ValueError(f"{path.name}:{line_number}: CPT text is empty.")
            out.extend({"text": piece} for piece in pieces)
    if not out:
        raise ValueError(f"{path.name}: no non-empty CPT text rows were found.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
            for row in out:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
    return rows_before, len(out)

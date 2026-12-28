"""Token-exact CPT preparation. Never let mlx-lm silently truncate a document."""
import json
import os
import pathlib
import tempfile
from collections.abc import Callable, Iterable, Iterator


def _fsync_parent_dir(path: pathlib.Path) -> None:
    """Best-effort directory sync so atomic replacements survive sudden power loss."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        directory_fd = os.open(os.fspath(path.parent), flags)
    except OSError:
        return
    try:
        try:
            os.fsync(directory_fd)
        except OSError:
            # Some filesystems do not support syncing directory descriptors.
            pass
    finally:
        try:
            os.close(directory_fd)
        except OSError:
            pass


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
    """Split text within a token budget while preserving all internal whitespace."""
    return list(iter_split_to_budget(text, count_tokens, budget))


def iter_split_to_budget(text: str, count_tokens, budget: int) -> Iterator[str]:
    """Yield token-safe pieces without retaining the complete list of pieces."""
    if budget < 1:
        raise ValueError("CPT context budget must be at least one token.")
    text = text.strip()
    if not text:
        return
    pending = [text]
    while pending:
        part = pending.pop()
        if count_tokens(part) <= budget:
            yield part
            continue
        if len(part) < 2:
            raise ValueError(
                f"A single-character CPT fragment exceeds the {budget}-token context budget."
            )
        cut = split_point(part)
        if not 0 < cut < len(part):
            cut = len(part) // 2
        elif part[cut].isspace():
            cut += 1  # Keep the separator with the preceding chunk.
        left, right = part[:cut], part[cut:]
        if not left or not right or (left == part and right == part):
            cut = len(part) // 2
            left, right = part[:cut], part[cut:]
        if right:
            pending.append(right)
        if left:
            pending.append(left)


def iter_character_chunks(text: str, max_chars: int) -> Iterator[str]:
    """Yield ordered text windows using the same whitespace-first split as Forge CPT."""
    limit = max(256, int(max_chars))
    remaining = text.strip()
    while len(remaining) > limit:
        cut = max(
            remaining.rfind(" ", 0, limit + 1),
            remaining.rfind("\n", 0, limit + 1),
            remaining.rfind("\t", 0, limit + 1),
        )
        if cut < limit // 2:
            cut = limit
        if cut < len(remaining) and remaining[cut].isspace():
            cut += 1  # Preserve the boundary whitespace in the emitted text.
        part = remaining[:cut]
        remaining = remaining[cut:]
        if part:
            yield part
    if remaining:
        yield remaining


def write_cpt_jsonl_stream(
    source_paths: Iterable[pathlib.Path],
    output_path: pathlib.Path,
    render_row: Callable[[dict, int], str],
    max_seq_length: int,
) -> tuple[int, int]:
    """Stream source JSONL files into a run-local CPT text file.

    Only one source row and one approximate character window are held at a
    time. Exact tokenizer fitting still runs in cpt_train.py before MLX starts.
    The destination is replaced atomically only after every source row succeeds.
    Returns (source_rows, output_chunks).
    """
    try:
        sequence_length = int(max_seq_length)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("CPT max sequence length must be a positive integer.") from exc
    if isinstance(max_seq_length, bool) or sequence_length < 1:
        raise ValueError("CPT max sequence length must be a positive integer.")
    max_chars = max(256, min(sequence_length * 2, 32768))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    source_rows = output_chunks = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=output_path.name + ".", suffix=".tmp", delete=False
        ) as sink:
            tmp_path = pathlib.Path(sink.name)
            for source in source_paths:
                source = pathlib.Path(source)
                if not source.is_file():
                    raise ValueError("CPT source dataset is missing: " + source.name)
                with source.open(encoding="utf-8") as handle:
                    for line_number, line in enumerate(handle, 1):
                        if not line.strip():
                            continue
                        source_rows += 1
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"{source.name}:{line_number}: invalid JSON ({exc.msg}).") from exc
                        if not isinstance(row, dict):
                            raise ValueError(f"{source.name}:{line_number}: each CPT row must be a JSON object.")
                        text = render_row(row, source_rows)
                        if not isinstance(text, str) or not text.strip():
                            raise ValueError(f"{source.name}:{line_number}: CPT text is empty.")
                        for piece in iter_character_chunks(text, max_chars):
                            sink.write(json.dumps({"text": piece}, ensure_ascii=False) + "\n")
                            output_chunks += 1
            if source_rows == 0 or output_chunks == 0:
                raise ValueError("CPT dataset contains no non-empty text.")
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(tmp_path, output_path)
        _fsync_parent_dir(output_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return source_rows, output_chunks


def refit_jsonl(path: pathlib.Path, count_tokens, budget: int) -> tuple[int, int]:
    """Token-exactly fit JSONL with bounded memory and an atomic replacement."""
    if budget < 1:
        raise ValueError("CPT context budget must be at least one token.")
    rows_before = rows_after = 0
    tmp_path = None
    try:
        with path.open(encoding="utf-8") as source, tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False
        ) as sink:
            tmp_path = pathlib.Path(sink.name)
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                rows_before += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path.name}:{line_number}: invalid JSON ({exc.msg}).") from exc
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise ValueError(f"{path.name}:{line_number}: CPT rows must contain a string 'text' field.")
                pieces = 0
                for piece in iter_split_to_budget(row["text"], count_tokens, budget):
                    sink.write(json.dumps({"text": piece}, ensure_ascii=False) + "\n")
                    rows_after += 1
                    pieces += 1
                if pieces == 0:
                    raise ValueError(f"{path.name}:{line_number}: CPT text is empty.")
            if rows_before == 0 or rows_after == 0:
                raise ValueError(f"{path.name}: no non-empty CPT text rows were found.")
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(tmp_path, path)
        _fsync_parent_dir(path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return rows_before, rows_after


def write_cpt_split_streams(
    source_paths: Iterable[pathlib.Path],
    train_path: pathlib.Path,
    valid_path: pathlib.Path,
    render_row: Callable[[dict, int], str],
    max_seq_length: int,
    fraction: float,
    seed: int | None,
) -> tuple[int, int]:
    """Stream source JSONL into run-local train and validation CPT text files.

    Source rows are never held in memory. The validation rows are chosen with the same
    rules as split_rows (at least 10 rows, at least one validation row, a seeded choice)
    but only their row numbers are kept, as a set. Both outputs are replaced atomically.
    Returns (train_chunks, valid_chunks).
    """
    import random

    sources = [pathlib.Path(source) for source in source_paths]
    for source in sources:
        if not source.is_file():
            raise ValueError("CPT source dataset is missing: " + source.name)

    def non_empty_lines():
        for source in sources:
            with source.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if line.strip():
                        yield source, line_number, line

    total_rows = sum(1 for _ in non_empty_lines())
    if total_rows < 10:
        raise ValueError("Validation split needs at least 10 examples.")
    valid_count = max(1, round(total_rows * fraction))
    if valid_count >= total_rows:
        raise ValueError("Validation split is too large for this dataset.")
    valid_rows = set(random.Random(seed if seed is not None else 0).sample(range(total_rows), valid_count))

    sequence_length = int(max_seq_length)
    if isinstance(max_seq_length, bool) or sequence_length < 1:
        raise ValueError("CPT max sequence length must be a positive integer.")
    max_chars = max(256, min(sequence_length * 2, 32768))
    train_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_paths: dict[str, pathlib.Path] = {}
    counts = {"train": 0, "valid": 0}
    sinks = {}
    try:
        for name, target in (("train", train_path), ("valid", valid_path)):
            handle = tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=target.parent,
                prefix=target.name + ".", suffix=".tmp", delete=False,
            )
            sinks[name] = handle
            tmp_paths[name] = pathlib.Path(handle.name)
        for index, (source, line_number, line) in enumerate(non_empty_lines()):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source.name}:{line_number}: invalid JSON ({exc.msg}).") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{source.name}:{line_number}: each CPT row must be a JSON object.")
            text = render_row(row, index + 1)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{source.name}:{line_number}: CPT text is empty.")
            name = "valid" if index in valid_rows else "train"
            for piece in iter_character_chunks(text, max_chars):
                sinks[name].write(json.dumps({"text": piece}, ensure_ascii=False) + "\n")
                counts[name] += 1
        if counts["train"] == 0 or counts["valid"] == 0:
            raise ValueError("CPT dataset split produced an empty train or validation set.")
        for handle in sinks.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        os.replace(tmp_paths["train"], train_path)
        os.replace(tmp_paths["valid"], valid_path)
        _fsync_parent_dir(train_path)
        tmp_paths = {}
    finally:
        for handle in sinks.values():
            if not handle.closed:
                handle.close()
        for tmp in tmp_paths.values():
            tmp.unlink(missing_ok=True)
    return counts["train"], counts["valid"]

"""Low-memory defaults for local continued pretraining."""


def _set_option(args: list[str], name: str, value: str) -> None:
    """Set one value option exactly once, repairing missing and repeated values."""
    flag = "--" + name
    normalized: list[str] = []
    found = False
    index = 0

    while index < len(args):
        item = args[index]
        if item == flag:
            if not found:
                normalized.extend((flag, value))
                found = True
            # A following option means this flag had no value. Leave that option
            # in place; otherwise consume the previous value.
            if index + 1 < len(args) and not args[index + 1].startswith("--"):
                index += 2
            else:
                index += 1
            continue
        if item.startswith(flag + "="):
            if not found:
                normalized.append(flag + "=" + value)
                found = True
            index += 1
            continue
        normalized.append(item)
        index += 1

    if not found:
        normalized.extend((flag, value))
    args[:] = normalized


def _ensure_flag(args: list[str], flag: str) -> None:
    """Force a store-true safety flag on, with no duplicate spellings."""
    normalized: list[str] = []
    found = False
    for item in args:
        if item == flag or item.startswith(flag + "=") or item == "--no-" + flag[2:]:
            if not found:
                normalized.append(flag)
                found = True
            continue
        normalized.append(item)
    if not found:
        normalized.append(flag)
    args[:] = normalized


def low_memory_profile(argv: list[str]) -> list[str]:
    """Force a one-example micro-batch and safe CPT defaults."""
    args = list(argv)
    _set_option(args, "batch-size", "1")
    if not any(item == "--max-seq-length" or item.startswith("--max-seq-length=") for item in args):
        _set_option(args, "max-seq-length", "1024")
    _ensure_flag(args, "--grad-checkpoint")
    return args

"""Low-memory defaults for local continued pretraining."""


def low_memory_profile(argv: list[str]) -> list[str]:
    """Force a one-example micro-batch and safe CPT defaults."""
    args = list(argv)

    def set_option(name: str, value: str) -> None:
        flag = "--" + name
        replacements = 0
        for index, item in enumerate(args):
            if item == flag and index + 1 < len(args):
                args[index + 1] = value
                replacements += 1
            elif item.startswith(flag + "="):
                args[index] = flag + "=" + value
                replacements += 1
        if replacements == 0:
            args.extend([flag, value])

    set_option("batch-size", "1")
    if not any(item == "--max-seq-length" or item.startswith("--max-seq-length=") for item in args):
        set_option("max-seq-length", "1024")
    grad_indexes = [index for index, item in enumerate(args) if item == "--grad-checkpoint"]
    for index in reversed(grad_indexes[1:]):
        args.pop(index)
    if not grad_indexes:
        args.append("--grad-checkpoint")
    return args

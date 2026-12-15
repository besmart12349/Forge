"""Dynamic system-RAM protection for Forge's local MLX training workers.

The governor maintains a 4 GB host-memory reserve plus a small polling buffer.
It bounds MLX allocations, trims the reusable MLX cache under pressure, and
lowers CPT's chunked-logit working set when available memory gets tight.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any

GIB = 1024 ** 3
DEFAULT_RESERVE_BYTES = 4 * GIB
DEFAULT_GUARD_BYTES = 512 * 1024 ** 2
DEFAULT_CACHE_LIMIT = 512 * 1024 ** 2


def _non_mlx_rss(process_rss: int, active: int, cache: int) -> int:
    return max(0, int(process_rss) - int(active) - int(cache))


def calculate_mlx_memory_limit(
    total_bytes: int,
    available_bytes: int,
    process_rss_bytes: int,
    active_bytes: int,
    cache_bytes: int,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
    guard_bytes: int = DEFAULT_GUARD_BYTES,
) -> int:
    """Return a live MLX allocator ceiling that leaves reserve + guard free."""
    total = max(0, int(total_bytes))
    available = max(0, int(available_bytes))
    active = max(0, int(active_bytes))
    non_mlx = _non_mlx_rss(process_rss_bytes, active, cache_bytes)
    physical_ceiling = max(0, total - max(0, int(reserve_bytes)) - non_mlx)
    available_ceiling = max(
        0,
        active + available - max(0, int(reserve_bytes))
        - max(0, int(guard_bytes)) - non_mlx,
    )
    # Never lower the cap below buffers that are already actively in use.
    return max(active, min(physical_ceiling, available_ceiling))


def cache_limit_for_available_memory(available_bytes: int, reserve_bytes: int = DEFAULT_RESERVE_BYTES) -> int:
    """Choose a conservative reusable-buffer cache ceiling from host headroom."""
    headroom = int(available_bytes) - int(reserve_bytes)
    if headroom >= 8 * GIB:
        return DEFAULT_CACHE_LIMIT
    if headroom >= 4 * GIB:
        return 256 * 1024 ** 2
    if headroom >= 1 * GIB:
        return 64 * 1024 ** 2
    return 0


def pressure_level(available_bytes: int, reserve_bytes: int = DEFAULT_RESERVE_BYTES) -> str:
    headroom = int(available_bytes) - int(reserve_bytes)
    if headroom <= DEFAULT_GUARD_BYTES:
        return "critical"
    if headroom <= 2 * GIB:
        return "high"
    if headroom <= 4 * GIB:
        return "elevated"
    return "normal"


def cpt_chunk_for_available_memory(available_bytes: int, reserve_bytes: int = DEFAULT_RESERVE_BYTES) -> int:
    """Shrink CPT's temporary logits chunk as the machine approaches its reserve."""
    headroom = int(available_bytes) - int(reserve_bytes)
    if headroom <= 2 * GIB:
        return 8
    if headroom <= 4 * GIB:
        return 16
    return 32


def _set_option(args: list[str], name: str, value: str) -> None:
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


def apply_local_training_profile(argv: list[str], total_memory_bytes: int, available_memory_bytes: int | None = None) -> tuple[list[str], dict[str, Any]]:
    """Conservatively pre-size local MLX runs for physical RAM.

    Text MLX training on systems up to 32 GiB uses a micro-batch of one,
    gradient checkpointing, and a conservative context ceiling. Explicitly
    smaller contexts are preserved. Vision training gets a one-example batch
    on the same constrained devices but receives no unsupported CLI flags.
    """
    args = list(argv)
    total_gib = max(0, int(total_memory_bytes)) / GIB
    is_module = len(args) >= 2 and args[0] == "-m"
    module = args[1] if is_module else ""
    script = args[0] if args and not is_module else ""
    is_cpt = bool(script and script.replace("\\", "/").endswith("cpt_train.py"))
    is_text = module == "mlx_lm" or is_cpt
    is_vision = module == "mlx_vlm.train"
    constrained = total_gib <= 32
    profile: dict[str, Any] = {
        "total_memory_gb": round(int(total_memory_bytes) / 1_000_000_000, 2),
        "available_memory_gb": round(int(available_memory_bytes) / 1_000_000_000, 2) if available_memory_bytes is not None else None,
        "reserve_gb": round(DEFAULT_RESERVE_BYTES / 1_000_000_000, 2),
        "micro_batch_size": None,
        "max_seq_length": None,
        "gradient_checkpointing": False,
        "target": "mlx_vlm" if is_vision else ("cpt" if is_cpt else "mlx_lm" if is_text else "unknown"),
    }
    if not (is_text or is_vision):
        return args, profile

    if constrained:
        _set_option(args, "batch-size", "1")
        profile["micro_batch_size"] = 1

    if is_text:
        if is_cpt:
            # CPT retains activations and computes a large vocabulary projection.
            # Use a stricter context ceiling than ordinary LoRA/SFT on the same Mac.
            context_ceiling = 256 if total_gib <= 16 else 512 if total_gib <= 24 else 1024 if total_gib <= 32 else 2048
        else:
            context_ceiling = 512 if total_gib <= 16 else 1024 if total_gib <= 24 else 2048 if total_gib <= 32 else 4096
        current = None
        for index, item in enumerate(args):
            if item == "--max-seq-length" and index + 1 < len(args):
                try:
                    current = int(args[index + 1])
                except ValueError:
                    current = None
                break
            if item.startswith("--max-seq-length="):
                try:
                    current = int(item.split("=", 1)[1])
                except ValueError:
                    current = None
                break
        if is_cpt and available_memory_bytes is not None:
            headroom = max(0, int(available_memory_bytes) - DEFAULT_RESERVE_BYTES)
            pressure_ceiling = 256 if headroom <= 2 * GIB else 512 if headroom <= 4 * GIB else 1024 if headroom <= 8 * GIB else 2048 if headroom <= 12 * GIB else 4096
            if pressure_ceiling < context_ceiling:
                profile["context_limit_reason"] = "available RAM is low before model loading; CPT context was reduced to protect the host"
            context_ceiling = min(context_ceiling, pressure_ceiling)
        effective = min(current, context_ceiling) if current and current > 0 else context_ceiling
        _set_option(args, "max-seq-length", str(effective))
        grad_indexes = [index for index, item in enumerate(args) if item == "--grad-checkpoint"]
        for index in reversed(grad_indexes[1:]):
            args.pop(index)
        if not grad_indexes:
            args.append("--grad-checkpoint")
        profile["max_seq_length"] = effective
        profile["gradient_checkpointing"] = True
    return args, profile


class MemoryGuard:
    """Monitor host headroom and dynamically tune the MLX allocator in-worker."""

    def __init__(self, reserve_bytes: int = DEFAULT_RESERVE_BYTES, interval: float = 2.0):
        self.reserve_bytes = max(1 * GIB, int(reserve_bytes))
        self.interval = max(0.5, float(interval))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._mx = None
        self._psutil = None
        self._process = None
        self._last_limit: int | None = None
        self._last_cache: int | None = None
        self._last_pressure: str | None = None
        self._last_chunk: int | None = None
        self._last_report = 0.0
        self._reported_pressure: str | None = None

    def start(self) -> bool:
        try:
            import mlx.core as mx
            import psutil
            self._mx = mx
            self._psutil = psutil
            self._process = psutil.Process(os.getpid())
            self._sample(force_report=True)
        except Exception as exc:
            print("FORGE_MEMORY_GUARD_WARNING " + str(exc).replace("\n", " ")[:300], flush=True)
            return False
        self._thread = threading.Thread(target=self._watch, name="forge-memory-guard", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=max(1.0, self.interval + 0.5))

    def _sample(self, force_report: bool = False) -> None:
        mx, psutil = self._mx, self._psutil
        if mx is None or psutil is None:
            return
        vm = psutil.virtual_memory()
        active = max(0, int(mx.get_active_memory()))
        cache = max(0, int(mx.get_cache_memory()))
        try:
            rss = max(0, int(self._process.memory_info().rss))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            rss = active + cache

        cache_limit = cache_limit_for_available_memory(vm.available, self.reserve_bytes)
        if self._last_cache is None or cache_limit != self._last_cache:
            mx.set_cache_limit(cache_limit)
            self._last_cache = cache_limit

        level = pressure_level(vm.available, self.reserve_bytes)
        # On high/critical pressure, proactively return inactive MLX buffers.
        # Do not wait for a pressure-level transition: other apps can consume
        # memory while Forge remains at the same pressure level.
        if level in {"high", "critical"} and cache > 0:
            mx.clear_cache()
            cache = max(0, int(mx.get_cache_memory()))
        self._last_pressure = level

        limit = calculate_mlx_memory_limit(
            vm.total, vm.available, rss, active, cache,
            reserve_bytes=self.reserve_bytes,
        )
        if self._last_limit is None or abs(limit - self._last_limit) >= 256 * 1024 ** 2:
            applied = max(active, limit, 256 * 1024 ** 2)
            mx.set_memory_limit(applied)
            self._last_limit = applied

        chunk = cpt_chunk_for_available_memory(vm.available, self.reserve_bytes)
        if chunk != self._last_chunk:
            os.environ["FORGE_CPT_LOSS_CHUNK"] = str(chunk)
            self._last_chunk = chunk

        now = time.monotonic()
        if (force_report or level != self._reported_pressure
                or now - self._last_report >= 20.0):
            payload = {
                "total_gb": round(vm.total / 1_000_000_000, 2),
                "available_gb": round(vm.available / 1_000_000_000, 2),
                "reserve_gb": round(self.reserve_bytes / 1_000_000_000, 2),
                "mlx_active_gb": round(active / 1_000_000_000, 2),
                "mlx_cache_gb": round(cache / 1_000_000_000, 2),
                "mlx_limit_gb": round(self._last_limit / 1_000_000_000, 2),
                "cache_limit_gb": round(cache_limit / 1_000_000_000, 2),
                "pressure": level,
                "cpt_loss_chunk_tokens": chunk,
            }
            import json
            print("FORGE_MEMORY_GUARD " + json.dumps(payload, separators=(",", ":")), flush=True)
            self._reported_pressure = level
            self._last_report = now

    def _watch(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self._sample()
            except Exception as exc:
                print("FORGE_MEMORY_GUARD_WARNING " + str(exc).replace("\n", " ")[:300], flush=True)
                # Avoid spinning or flooding logs if the telemetry API fails.
                self._stop.wait(max(5.0, self.interval * 3))


def main(argv: list[str] | None = None) -> int:
    import runpy
    import sys
    import psutil

    target = list(sys.argv[1:] if argv is None else argv)
    if target[:1] == ["--"]:
        target = target[1:]
    if not target:
        raise SystemExit("Forge training worker requires a local MLX command.")

    total_memory = int(psutil.virtual_memory().total)
    available_memory = int(psutil.virtual_memory().available)
    target, profile = apply_local_training_profile(target, total_memory, available_memory)
    print("FORGE_MEMORY_PROFILE " + __import__("json").dumps(profile, separators=(",", ":")), flush=True)

    reserve_raw = os.environ.get("FORGE_MEMORY_RESERVE_GB", "4")
    try:
        reserve = int(float(reserve_raw) * 1_000_000_000)
    except ValueError:
        reserve = DEFAULT_RESERVE_BYTES
    except OverflowError:
        reserve = DEFAULT_RESERVE_BYTES
    if reserve < 1 * GIB:
        reserve = DEFAULT_RESERVE_BYTES
    interval_raw = os.environ.get("FORGE_MEMORY_GUARD_INTERVAL", "2")
    try:
        interval = float(interval_raw)
    except ValueError:
        interval = 2.0
    if interval < 0.5 or interval != interval or interval == float("inf"):
        interval = 2.0

    # CPT starts with the smallest safe logits chunk for the installed RAM.
    # The watcher can lower/raise it dynamically as system headroom changes.
    if profile.get("target") == "cpt":
        total_gib = total_memory / GIB
        initial_chunk = 8 if total_gib <= 24 else 16 if total_gib <= 32 else 32
        os.environ["FORGE_CPT_LOSS_CHUNK"] = str(initial_chunk)
        profile["initial_cpt_loss_chunk_tokens"] = initial_chunk
        print("FORGE_MEMORY_PROFILE " + __import__("json").dumps(profile, separators=(",", ":")), flush=True)
    guard = MemoryGuard(reserve_bytes=reserve, interval=interval)
    if not guard.start():
        raise RuntimeError("Forge could not activate its MLX RAM governor. Training was stopped rather than running without the 4 GB system-memory reserve.")
    try:
        if len(target) >= 2 and target[0] == "-m":
            module = target[1]
            sys.argv = [module, *target[2:]]
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        else:
            script = target[0]
            sys.argv = [script, *target[1:]]
            runpy.run_path(script, run_name="__main__")
    finally:
        guard.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

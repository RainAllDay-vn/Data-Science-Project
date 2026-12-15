"""Strict RAM budgeting for the EDA helpers (zero external dependencies).

The notebook runs over 22k+ Parquet shards on memory-constrained machines, so
every loader cooperates with a hard process-RSS cap:

- :data:`DEFAULT_MAX_RAM_MB` (overridable via the ``EDA_MAX_RAM_MB`` env var)
  fixes the ceiling; :func:`get_active_ram_cap_mb` resolves it from an explicit
  argument, the environment, the value installed by :func:`configure_memory_cap`,
  or the default, in that order.
- :func:`get_process_rss_mb` reads the *live* resident set size from
  ``/proc/self/status`` (Linux) with a ``resource`` fallback.
- :func:`trim_memory` returns freed Python/Arrow/heap buffers to the OS:
  ``gc.collect()``, PyArrow's ``default_memory_pool().release_unused()``, and
  glibc's ``malloc_trim(0)`` (best-effort, 1 when pages were returned).
- :func:`configure_memory_cap` pins PyArrow's CPU/IO thread pools to 2 threads
  each (PyArrow defaults to 16/8, whose concurrent readers inflate RSS and
  leak mimalloc arenas across thousands of files), trims, and records the cap.
- :func:`check_ram_budget` raises :class:`MemoryBudgetExceeded` (a
  :class:`MemoryError` subclass) the moment live RSS exceeds the cap, after a
  best-effort trim once RSS crosses 75% of it — so bulk loads stop cleanly
  instead of swapping or being OOM-killed.

Only the standard library is imported at module level (``gc``, ``os``,
``sys``, ``ctypes``, ``resource``); PyArrow is touched only when it is already
present in :data:`sys.modules`, keeping this module importable in isolation.
"""

from __future__ import annotations

import ctypes
import gc
import os
import sys

DEFAULT_MAX_RAM_MB = 1536
ENV_MAX_RAM_MB = "EDA_MAX_RAM_MB"

_active_cap_mb: int | None = None
_libc: ctypes.CDLL | None = None
_libc_loaded: bool = False


def _get_libc() -> ctypes.CDLL | None:
    global _libc, _libc_loaded
    if not _libc_loaded:
        _libc_loaded = True
        try:
            _libc = ctypes.CDLL("libc.so.6")
        except Exception:
            _libc = None
    return _libc


class MemoryBudgetExceeded(MemoryError):
    """Raised when the live process RSS exceeds the configured RAM cap."""


def _validate_cap_mb(cap_mb: int) -> int:
    if isinstance(cap_mb, bool) or not isinstance(cap_mb, (int, float)) or int(cap_mb) != cap_mb:
        raise ValueError(f"RAM cap must be a whole number of MB, got {cap_mb!r}")
    cap_mb = int(cap_mb)
    if cap_mb <= 0:
        raise ValueError(f"RAM cap must be a positive number of MB, got {cap_mb}")
    return cap_mb


def get_active_ram_cap_mb(max_ram_mb: int | None = None) -> int:
    """Resolve the active RAM cap in MB.

    Order: explicit ``max_ram_mb`` argument, the ``EDA_MAX_RAM_MB`` environment
    variable, the cap recorded by :func:`configure_memory_cap`, and finally
    :data:`DEFAULT_MAX_RAM_MB`. Raises ``ValueError`` for non-positive or
    non-integer values.
    """
    if max_ram_mb is not None:
        return _validate_cap_mb(max_ram_mb)
    raw = os.environ.get(ENV_MAX_RAM_MB)
    if raw:
        try:
            return _validate_cap_mb(int(raw))
        except ValueError as exc:
            raise ValueError(f"Invalid {ENV_MAX_RAM_MB}={raw!r}: {exc}") from None
    if _active_cap_mb is not None:
        return _active_cap_mb
    return DEFAULT_MAX_RAM_MB


def get_process_rss_mb() -> float:
    """Current resident set size of this process in MB.

    Reads the live ``VmRSS:`` line from ``/proc/self/status`` on Linux and
    falls back to ``resource.getrusage(...).ru_maxrss`` (peak, KiB on Linux)
    where ``/proc`` is unavailable.
    """
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


def release_buffers() -> int:
    """Release freed Arrow/malloc buffers to the OS without a GC pass.

    Streaming loaders call this after every batch: batch objects are acyclic
    and already freed by refcounting, so returning their heap/Arrow pages
    straight away bounds RSS between shard checkpoints without paying for a
    full garbage collection over the growing accumulated frame. Returns
    ``malloc_trim``'s 1/0; every step is best-effort.
    """
    pyarrow = sys.modules.get("pyarrow")
    if pyarrow is not None:
        try:
            pyarrow.default_memory_pool().release_unused()
        except Exception:
            pass
    libc = _get_libc()
    if libc is None:
        return 0
    try:
        return int(libc.malloc_trim(0))
    except Exception:
        return 0


def trim_memory() -> int:
    """Release freed buffers back to the OS; returns ``malloc_trim``'s 1/0.

    Runs ``gc.collect()``, releases PyArrow's unused pool chunks (when PyArrow
    is loaded), and asks glibc to trim the malloc heap via
    ``libc.malloc_trim(0)``. Every step is best-effort: on platforms without
    glibc the function still collects and returns 0.
    """
    gc.collect()
    return release_buffers()


def configure_memory_cap(max_ram_mb: int | None = None) -> int:
    """Install the RAM cap, pin PyArrow to 2 CPU/IO threads, and trim.

    PyArrow's defaults (16 CPU / 8 IO threads) spawn concurrent readers whose
    arenas stay resident across thousands of small Parquet files; two threads
    keep shards streaming with a fraction of the overhead. Returns the active
    cap in MB.
    """
    global _active_cap_mb
    _active_cap_mb = get_active_ram_cap_mb(max_ram_mb)
    pyarrow = sys.modules.get("pyarrow")
    if pyarrow is not None:
        try:
            pyarrow.set_cpu_count(2)
            pyarrow.set_io_thread_count(2)
        except Exception:
            pass
    libc = _get_libc()
    if libc is not None:
        # Keep large transient allocations (patch/problem texts, Arrow batch
        # buffers) mmap-serviced and readily returnable: glibc otherwise
        # raises its mmap threshold after the first large frees and retains
        # fragmented heap arenas, letting RSS drift far past the live set
        # between trims during long streaming scans.
        try:
            libc.mallopt(-3, 65536)  # M_MMAP_THRESHOLD
            libc.mallopt(-1, 65536)  # M_TRIM_THRESHOLD
            libc.mallopt(-8, 2)  # M_ARENA_MAX
        except Exception:
            pass
    trim_memory()
    return _active_cap_mb


def check_ram_budget(max_ram_mb: int | None = None, context: str = "") -> float:
    """Verify live RSS against the cap, trimming first past 75% of it.

    Returns the current RSS in MB; raises :class:`MemoryBudgetExceeded` when
    RSS still exceeds the cap after the trim pass.
    """
    cap = get_active_ram_cap_mb(max_ram_mb)
    rss = get_process_rss_mb()
    if rss > cap * 0.75:
        trim_memory()
        rss = get_process_rss_mb()
    if rss > cap:
        raise MemoryBudgetExceeded(
            f"Process RSS {rss:.1f} MB exceeded cap {cap} MB" + (f" during {context}" if context else "")
        )
    return rss

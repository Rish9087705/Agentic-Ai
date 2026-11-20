"""
Memory safety.

* Marks this process as the preferred victim of the Linux OOM killer, so if
  the machine does run out of memory the kernel stops *us* instead of the
  user's editor, browser or desktop.
* Refuses to start model-heavy work when free memory is clearly insufficient,
  with a clear message instead of a kernel kill.
* A watchdog thread frees caches and logs a warning when free RAM gets low,
  and the LLM prompt cache is sized to what the machine can spare.
"""
import gc
import logging
import os
import sys
import threading
import time
from typing import Callable, List, Optional

log = logging.getLogger("memguard")

_LOW_GB = 1.0  # warn + free caches below this much available RAM
_CRITICAL_GB = 0.5  # refuse to start new heavy work below this


def available_gb() -> float:
    try:
        import psutil

        return psutil.virtual_memory().available / 1e9
    except Exception:
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024 / 1e9
        except Exception:
            pass
    return 8.0


def rss_gb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return 0.0


def prefer_this_process_for_oom():
    """Linux: let the kernel kill this process first if memory runs out (never other apps)."""
    if not sys.platform.startswith("linux"):
        return
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("900")
    except OSError as e:
        log.debug("could not set oom_score_adj: %s", e)


def require_memory(need_gb: float, what: str):
    """Raise a clear error instead of letting the kernel kill the process."""
    free = available_gb()
    if free < max(_CRITICAL_GB, need_gb):
        raise MemoryError(
            f"Not enough free memory to {what}: {free:.1f} GB available, about {need_gb:.1f} GB needed. "
            "Close other applications or choose a smaller model (LLM_MODEL=qwen2.5-1.5b)."
        )


def prompt_cache_bytes() -> int:
    """Size for llama.cpp's RAM prompt cache: generous on big machines, off on tight ones."""
    free = available_gb()
    if free < 4.0:
        return 0
    return int(min(512 * 1024 * 1024, free * 0.05 * 1e9))


class MemoryWatchdog:
    def __init__(self, interval: float = 2.0):
        self.interval = interval
        self._releasers: List[Callable[[], None]] = []
        self._thread: Optional[threading.Thread] = None
        self._last_warning = 0.0

    def add_releaser(self, fn: Callable[[], None]):
        self._releasers.append(fn)

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="memguard", daemon=True)
            self._thread.start()

    def _run(self):
        while True:
            time.sleep(self.interval)
            free = available_gb()
            if free < _LOW_GB:
                for fn in self._releasers:
                    try:
                        fn()
                    except Exception:
                        pass
                gc.collect()
                if time.time() - self._last_warning > 30:
                    self._last_warning = time.time()
                    log.warning("Low system memory: %.1f GB free (this process uses %.1f GB). Caches released.",
                                free, rss_gb())

"""
Shared, lazily-created services.

Each heavy component (embedding model, vector store, LLM, speech models) is
created at most once per process and shared by every agent. `preload()`
warms them up on a background thread while the user is still typing, so
the first request does not pay the full model-loading cost.
"""
import logging
import threading
from typing import Callable, Dict

import config
from core import hardware, memguard

log = logging.getLogger("runtime")

PRELOAD_THREAD = "preload"


class _QuietPreload(logging.Filter):
    """Keep background loading from printing over the interactive prompt."""

    def filter(self, record):
        return threading.current_thread().name != PRELOAD_THREAD or record.levelno >= logging.WARNING


class Runtime:
    def __init__(self):
        self.hw = hardware.detect()
        self._cache: Dict[str, object] = {}
        self._locks: Dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        memguard.prefer_this_process_for_oom()
        self.watchdog = memguard.MemoryWatchdog()
        self.watchdog.add_releaser(self._release_caches)
        self.watchdog.start()

    def _release_caches(self):
        llm = self._cache.get("llm")
        if llm is not None:
            llm.release_caches()

    def _get(self, name: str, factory: Callable[[], object]):
        if name in self._cache:
            return self._cache[name]
        with self._locks_guard:
            lock = self._locks.setdefault(name, threading.Lock())
        with lock:
            if name not in self._cache:
                self._cache[name] = factory()
        return self._cache[name]

    def is_loaded(self, name: str) -> bool:
        return name in self._cache

    # -- services ----------------------------------------------------------
    @property
    def embedder(self):
        from rag.embedder import LocalEmbedder

        return self._get("embedder", LocalEmbedder)

    @property
    def store(self):
        from rag.vector_store import VectorStore

        def make():
            emb = self.embedder
            return VectorStore(config.STORE_DIR, emb.model_name, emb.dim)

        return self._get("store", make)

    @property
    def stats(self):
        from core.stats import Stats

        return self._get("stats", lambda: Stats(self.store.conn))

    @property
    def reranker(self):
        """Cross-encoder reranker, or None when disabled / unavailable."""
        if not config.RERANK_MODEL:
            return None

        def make():
            try:
                from rag.reranker import Reranker

                return Reranker()
            except Exception as e:
                log.warning("Reranker unavailable (%s); using vector + keyword ranking only.", e)
                return None

        return self._get("reranker", make)

    def get_llm(self, allow_download: bool = True):
        from models.llm_engine import load_llm

        def make():
            llm = load_llm(self.hw, allow_download=allow_download)
            try:
                llm.stats = self.stats
            except Exception as e:  # stats are optional
                log.debug("stats unavailable: %s", e)
            return llm

        return self._get("llm", make)

    @property
    def llm(self):
        return self.get_llm()

    @property
    def transcriber(self):
        from ai.transcriber import Transcriber

        return self._get("transcriber", Transcriber)

    @property
    def tts(self):
        from ai.tts import TTS

        return self._get("tts", TTS)

    # -- warm-up -----------------------------------------------------------
    def preload(self):
        if not config.PRELOAD_MODELS:
            return
        for h in logging.getLogger().handlers:
            h.addFilter(_QuietPreload())

        def work():
            from models.model_catalog import ModelNotDownloaded

            try:
                # Only warm the embedder if it has been used before (i.e. it is
                # cached locally); a first-run download should be visible.
                if (config.STORE_DIR / "store.sqlite").exists():
                    self.store
                    self.reranker
                self.get_llm(allow_download=False)
            except ModelNotDownloaded:
                pass  # downloaded with progress output on first real use
            except Exception as e:
                log.debug("preload failed: %s", e)

        threading.Thread(target=work, name=PRELOAD_THREAD, daemon=True).start()

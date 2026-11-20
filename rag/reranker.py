"""
Cross-encoder reranking. A cross-encoder reads the question and a passage
together, so it judges relevance far better than embedding distance alone.
It is only run on a small candidate pool, which keeps it cheap.
"""
import logging
import time
import warnings
from typing import Dict, List

import config
from core import hardware
from models.model_catalog import ort_use_cuda

log = logging.getLogger("reranker")


class Reranker:
    def __init__(self, model_name: str = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        import onnxruntime as ort

        self.model_name = model_name or config.RERANK_MODEL
        hw = hardware.detect()
        providers = ["CPUExecutionProvider"]
        if hw.is_cuda and "CUDAExecutionProvider" in ort.get_available_providers() and ort_use_cuda(hw):
            hardware.preload_cuda_libs()
            providers.insert(0, ("CUDAExecutionProvider", hardware.ort_cuda_options()))
        t0 = time.time()
        ort.set_default_logger_severity(4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:  # cached model first (offline-safe), download only if missing
                self.model = TextCrossEncoder(self.model_name, providers=providers, threads=hw.cpu_physical,
                                              local_files_only=True)
            except Exception:
                self.model = TextCrossEncoder(self.model_name, providers=providers, threads=hw.cpu_physical)
        self.device = "cuda" if "CUDAExecutionProvider" in self._active_providers() else "cpu"
        log.info("Loaded reranker %s (%s) in %.1fs", self.model_name, self.device, time.time() - t0)

    def _active_providers(self):
        session = self.model
        for _ in range(4):
            if hasattr(session, "get_providers"):
                return session.get_providers()
            session = getattr(session, "model", None)
            if session is None:
                break
        return []

    def rerank(self, query: str, hits: List[Dict], top_k: int) -> List[Dict]:
        if not hits:
            return []
        scores = list(self.model.rerank(query, [h["text"] for h in hits]))
        for h, s in zip(hits, scores):
            h["rerank_score"] = float(s)
        hits.sort(key=lambda h: h["rerank_score"], reverse=True)
        return hits[:top_k]

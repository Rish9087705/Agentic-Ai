"""
Text embedding with automatic backend / device selection.

Prefers FastEmbed (ONNX Runtime: small, fast on CPU, uses CUDA when
onnxruntime-gpu is installed). Falls back to sentence-transformers (PyTorch,
uses CUDA / Apple MPS when available). Vectors are always L2-normalised
float32, so a dot product equals cosine similarity.
"""
import logging
import time
import warnings
from typing import List

import numpy as np

import config
from core import hardware
from models.model_catalog import ort_use_cuda

log = logging.getLogger("embedder")

# Short names accepted for backwards compatibility with older configs
_ALIASES = {
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
}


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


class LocalEmbedder:
    def __init__(self, model_name: str = None):
        self.model_name = _ALIASES.get(model_name or config.EMBEDDING_MODEL, model_name or config.EMBEDDING_MODEL)
        self.hw = hardware.detect()
        t0 = time.time()
        try:
            self._init_fastembed()
        except ImportError:
            self._init_sentence_transformers()
        log.info("Loaded %s (%s, %s, dim=%d) in %.1fs", self.model_name, self.backend, self.device,
                 self.dim, time.time() - t0)

    # -- backends ----------------------------------------------------------
    def _init_fastembed(self):
        from fastembed import TextEmbedding
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        self.device = "cpu"
        if self.hw.is_cuda and "CUDAExecutionProvider" in ort.get_available_providers() and ort_use_cuda(self.hw):
            hardware.preload_cuda_libs()
            providers.insert(0, ("CUDAExecutionProvider", hardware.ort_cuda_options()))
        ort.set_default_logger_severity(4)  # provider fallback is handled below, not by ORT log lines
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            # Cached model first (works offline, no hub round-trip); download only if missing.
            try:
                self.model = TextEmbedding(self.model_name, providers=providers, threads=self.hw.cpu_physical,
                                           local_files_only=True)
            except Exception:
                self.model = TextEmbedding(self.model_name, providers=providers, threads=self.hw.cpu_physical)
        self.backend = "fastembed"
        self.dim = len(next(iter(self.model.embed(["dimension probe"]))))
        if any(p[0] == "CUDAExecutionProvider" for p in providers if isinstance(p, tuple)):
            if "CUDAExecutionProvider" in self._active_providers():
                self.device = "cuda"
            else:
                log.info("ONNX CUDA provider unavailable (missing CUDA 12 runtime libs); embeddings on CPU.")

    def _active_providers(self):
        """Providers the ONNX session actually ended up with."""
        session = self.model
        for _ in range(4):  # fastembed wraps the InferenceSession a few levels deep
            if hasattr(session, "get_providers"):
                return session.get_providers()
            session = getattr(session, "model", None)
            if session is None:
                break
        return []

    def _init_sentence_transformers(self):
        from sentence_transformers import SentenceTransformer
        import torch

        if self.hw.is_cuda and torch.cuda.is_available():
            self.device = "cuda"
        elif self.hw.gpu_backend == "metal" and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        self.model = SentenceTransformer(self.model_name, device=self.device)
        if self.device == "cuda":
            self.model.half()
        self.backend = "sentence-transformers"
        self.dim = self.model.get_sentence_embedding_dimension()

    # -- public API --------------------------------------------------------
    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed passages/documents. Returns (n, dim) normalised float32."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = 256 if self.device != "cpu" else 64
        if self.backend == "fastembed":
            # No multi-process workers: each would load its own copy of the model into RAM.
            vecs = list(self.model.passage_embed(texts, batch_size=batch))
            return _normalize(np.stack(vecs))
        vecs = self.model.encode(texts, batch_size=batch, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=len(texts) > 500)
        return _normalize(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a search query (adds the model's query instruction if it has one)."""
        if self.backend == "fastembed":
            return _normalize(next(iter(self.model.query_embed(text))))[0]
        prefix = "Represent this sentence for searching relevant passages: " if "bge" in self.model_name.lower() else ""
        return self.embed([prefix + text])[0]

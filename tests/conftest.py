import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.hardware import HardwareProfile  # noqa: E402


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder."""

    model_name = "fake"
    dim = 64

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w.strip(".,!?")) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms

    def embed_query(self, text):
        return self.embed([text])[0]


class FakeLLM:
    name = "fake"
    description = "fake llm"

    def __init__(self, n_ctx=512):
        self.n_ctx = n_ctx
        self.calls = []

    def count_tokens(self, text):
        return len(text.split())

    def chat(self, messages, max_tokens=512, temperature=None, on_token=None, **kw):
        self.calls.append(messages)
        out = f"summary-{len(self.calls)}"
        if on_token:
            on_token(out)
        return out

    def generate(self, prompt, max_tokens=512, system=None, **kw):
        return self.chat([{"role": "user", "content": prompt}], max_tokens, **kw)


class FakeRuntime:
    def __init__(self, tmp_path, n_ctx=512, gpu=False):
        from rag.vector_store import VectorStore

        self.hw = HardwareProfile("Linux", "x86_64", 4, 8, 16, 8, "cuda" if gpu else "none")
        self.embedder = FakeEmbedder()
        self.reranker = None
        self.llm = FakeLLM(n_ctx)
        from core.stats import Stats

        self.stats = Stats()
        self.store = VectorStore(tmp_path / "store", self.embedder.model_name, self.embedder.dim)
        self._loaded = {"llm", "embedder", "store"}

    def is_loaded(self, name):
        return name in self._loaded


@pytest.fixture
def runtime(tmp_path):
    rt = FakeRuntime(tmp_path)
    yield rt
    rt.store.close()

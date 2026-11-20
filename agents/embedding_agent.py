import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from agents.base_agent import BaseAgent
from rag.vector_store import sha256

log = logging.getLogger("embedder")


@dataclass
class IndexedDocument:
    doc_id: str
    source: str
    vectors: np.ndarray
    already_indexed: bool
    newly_embedded: int


class EmbeddingAgent(BaseAgent):
    """Embeds chunks and stores them in the persistent RAG store (with caching)."""

    def __init__(self, runtime):
        super().__init__("embedding", runtime)

    def embed_chunks(self, chunks: list) -> np.ndarray:
        return self.runtime.embedder.embed(chunks)

    def index_document(self, source: str, text: str, chunks: List[str],
                       metadatas: Optional[List[dict]] = None, doc_meta: Optional[dict] = None) -> IndexedDocument:
        store = self.runtime.store
        content_hash = sha256(text)

        existing = store.find_document(content_hash)
        if existing:
            return IndexedDocument(existing, source, store.document_vectors(existing), True, 0)

        # Reuse embeddings for any chunk text seen before; embed the rest in one batch.
        hashes = [sha256(c) for c in chunks]
        cached = store.cached_embeddings(hashes)
        todo = [i for i, h in enumerate(hashes) if h not in cached]
        vectors = np.zeros((len(chunks), store.dim), dtype=np.float32)
        if todo:
            vectors[todo] = self.embed_chunks([chunks[i] for i in todo])
        for i, h in enumerate(hashes):
            if h in cached:
                vectors[i] = cached[h]

        metadatas = metadatas or [{"source": source, "chunk_index": i} for i in range(len(chunks))]
        doc_id = store.add_document(source, content_hash, chunks, vectors, metadatas, doc_meta)
        return IndexedDocument(doc_id, source, vectors, False, len(todo))

    def reembed_missing(self) -> int:
        """Re-embed chunks left without vectors (e.g. after switching embedding model)."""
        store = self.runtime.store
        rows = store.chunks_missing_embeddings()
        if rows:
            log.info("Re-embedding %d stored chunks for the new embedding model...", len(rows))
            store.set_embeddings([r[0] for r in rows], self.embed_chunks([r[1] for r in rows]))
        return len(rows)

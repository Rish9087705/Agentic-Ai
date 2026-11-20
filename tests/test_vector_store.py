import numpy as np

from agents.embedding_agent import EmbeddingAgent


def test_index_and_search(runtime):
    agent = EmbeddingAgent(runtime)
    chunks = ["cats are small furry animals", "the stock market fell sharply today", "python is a programming language"]
    doc = agent.index_document("a.txt", "\n".join(chunks), chunks)
    assert not doc.already_indexed and doc.newly_embedded == 3

    q = runtime.embedder.embed_query("stock market")
    hits = runtime.store.search(q, "stock market", k=2)
    assert hits[0]["text"] == chunks[1]
    assert hits[0]["source"] == "a.txt"


def test_dedupe_and_embedding_cache(runtime):
    agent = EmbeddingAgent(runtime)
    chunks = ["alpha beta gamma", "delta epsilon"]
    first = agent.index_document("a.txt", "x", chunks)
    again = agent.index_document("a.txt", "x", chunks)
    assert again.already_indexed and again.doc_id == first.doc_id
    assert np.allclose(again.vectors, first.vectors)

    other = agent.index_document("b.txt", "y", chunks + ["new chunk"])
    assert other.newly_embedded == 1
    assert runtime.store.stats() == {**runtime.store.stats(), "documents": 2, "chunks": 5}


def test_persistence_and_delete(runtime, tmp_path):
    from rag.vector_store import VectorStore

    agent = EmbeddingAgent(runtime)
    agent.index_document("a.txt", "x", ["one two three"])
    agent.index_document("b.txt", "y", ["four five six"])
    reopened = VectorStore(tmp_path / "store", "fake", runtime.embedder.dim)
    assert reopened.stats()["chunks"] == 2
    assert reopened.delete_source("a.txt") == 1
    assert reopened.stats()["chunks"] == 1
    hits = reopened.search(runtime.embedder.embed_query("one"), "one", k=5)
    assert all(h["source"] == "b.txt" for h in hits)
    reopened.close()


def test_embedder_change_clears_vectors(runtime, tmp_path):
    from rag.vector_store import VectorStore

    EmbeddingAgent(runtime).index_document("a.txt", "x", ["one two"])
    runtime.store.close()
    changed = VectorStore(tmp_path / "store", "other-model", runtime.embedder.dim)
    assert changed.stats()["chunks"] == 0
    assert len(changed.chunks_missing_embeddings()) == 1
    changed.close()


def test_keyword_search_finds_rare_terms(runtime):
    agent = EmbeddingAgent(runtime)
    chunks = [f"generic filler text number {i}" for i in range(30)] + ["invoice XJ-4471 was paid"]
    agent.index_document("a.txt", "z", chunks)
    hits = runtime.store.search(runtime.embedder.embed_query("XJ"), "invoice XJ", k=3)
    assert any("XJ-4471" in h["text"] for h in hits)


def test_summary_cache(runtime):
    store = runtime.store
    assert store.get_summary("h", "model-a") is None
    store.set_summary("h", "model-a", "a summary")
    assert store.get_summary("h", "model-a") == "a summary"
    assert store.get_summary("h", "model-b") is None
    store.set_summary("h", "model-a", "updated")
    assert store.get_summary("h", "model-a") == "updated"


def test_search_dedupes_identical_passages(runtime):
    agent = EmbeddingAgent(runtime)
    agent.index_document("v1.pdf", "x", ["retail banking serves consumers", "other text"])
    agent.index_document("v2.pdf", "y", ["retail banking serves consumers", "different tail"])
    hits = runtime.store.search(runtime.embedder.embed_query("retail banking"), "retail banking", k=5)
    assert len([h for h in hits if h["text"] == "retail banking serves consumers"]) == 1

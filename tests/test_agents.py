from agents.embedding_agent import EmbeddingAgent
from agents.rag_agent import RAGAgent
from agents.summarization_agent import SummarizationAgent
from evaluation.scorer import compute_metrics
from utils.helpers import chunk_text


def test_single_pass_when_it_fits(runtime):
    s = SummarizationAgent(runtime)
    out = s.summarize_text("short text " * 20, max_tokens=100)
    assert out == "summary-1"
    assert len(runtime.llm.calls) == 1


def test_map_reduce_for_long_text(runtime):
    s = SummarizationAgent(runtime)
    text = " ".join(f"Fact {i} matters." for i in range(1000))
    streamed = []
    out = s.summarize_text(text, max_tokens=100, on_token=streamed.append)
    assert len(runtime.llm.calls) > 2  # several map calls + reduce
    assert out and streamed


def test_representative_selection_caps_calls(runtime, monkeypatch):
    monkeypatch.setattr("config.SUMMARY_MAX_PARTS", 2)
    s = SummarizationAgent(runtime)
    text = " ".join(f"Topic {i % 37} sentence {i} here." for i in range(4000))
    chunks = chunk_text(text, 100, 0)
    vectors = runtime.embedder.embed(chunks)
    s.summarize_text(text, chunks, vectors, max_tokens=100)
    assert len(runtime.llm.calls) <= 2 + 1


def test_rag_answer_returns_sources(runtime):
    EmbeddingAgent(runtime).index_document("bank.txt", "t", ["retail banking serves individual consumers",
                                                            "volcanoes erupt molten rock"])
    answer, hits = RAGAgent(runtime).answer("what is retail banking", top_k=1)
    assert answer.startswith("summary-")
    assert hits[0]["source"] == "bank.txt"
    prompt = runtime.llm.calls[-1][-1]["content"]
    assert "[1]" in prompt and "retail banking" in prompt


def test_rag_empty_store(runtime):
    answer, hits = RAGAgent(runtime).answer("anything")
    assert hits == [] and "No indexed documents" in answer


def test_metrics(runtime):
    chunks = ["the cat sat on the mat", "dogs bark loudly at night"]
    vecs = runtime.embedder.embed(chunks)
    m = compute_metrics("The cat sat on the mat. Dogs bark at night.", " ".join(chunks), vecs, runtime.embedder)
    assert 0 < m["semantic_similarity"] <= 1
    assert 0 < m["coverage"] <= 1
    assert m["compression_ratio"] > 0

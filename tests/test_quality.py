import config
from agents.rag_agent import RAGAgent, _merge_overlap
from core.document import Document
from core.pipeline import Pipeline
from core.stats import Stats


def test_merge_overlap():
    a = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
    b = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two"
    merged = _merge_overlap(a, b, min_overlap=5)
    assert merged.split().count("twelve") == 1 and merged.endswith("twenty-one twenty-two")
    assert _merge_overlap("a b c", "x y z", min_overlap=2) == "a b c x y z"


def test_sessions(runtime):
    s = runtime.store
    created = s.create_session("First")
    assert s.list_sessions()[0]["id"] == created["id"]
    s.append_session(created["id"], [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    assert len(s.get_session(created["id"])["messages"]) == 2
    assert s.list_sessions()[0]["messages"] == 2
    assert s.rename_session(created["id"], "Renamed") and s.get_session(created["id"])["title"] == "Renamed"
    assert s.delete_session(created["id"]) and s.get_session(created["id"]) is None


def test_neighbors_and_context_expansion(runtime, monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_EXPAND", True)
    monkeypatch.setattr(config, "MULTI_QUERY", False)
    pipe = Pipeline(runtime)
    text = " ".join(f"Sentence {i} about topic {i % 7} is here." for i in range(600))
    pipe.index([Document.from_text("long.txt", text)])
    rag = RAGAgent(runtime)
    hits = rag.retrieve("topic 3", k=1)
    assert hits and hits[0].get("doc_id")
    neighbors = runtime.store.neighbors(hits[0]["doc_id"], hits[0]["chunk_index"], radius=1)
    assert 2 <= len(neighbors) <= 3
    expanded = rag._expand(hits[0])
    assert len(expanded) > len(hits[0]["text"])


def test_multi_query_fusion(runtime, monkeypatch):
    monkeypatch.setattr(config, "MULTI_QUERY", True)
    pipe = Pipeline(runtime)
    pipe.index([Document.from_text("a.txt", "Dogs bark loudly at night. Cats purr softly. Fish swim in water.")])
    rag = RAGAgent(runtime)
    # the fake LLM answers "summary-N": one extra query, never the original question
    extra = rag.rewrite_queries("what do dogs do")
    assert len(extra) <= 2 and "what do dogs do" not in extra
    hits = rag.retrieve("dogs", k=2, extra_queries=["bark at night"])
    assert hits and "score" in hits[0]


def test_stats_record_and_summary():
    st = Stats()
    st.record_generation("answer", 50, 2.0)
    st.record_generation("summary", 100, 2.0)
    st.bump("questions")
    s = st.summary()
    assert s["generations"] == 2 and s["last_tok_s"] == 50.0 and s["avg_tok_s"] == 37.5 and s["questions"] == 1
    assert st.recent_events()[-1]["kind"] == "summary"


def test_llm_stats_hook(runtime):
    pipe = Pipeline(runtime)
    pipe.index([Document.from_text("a.txt", "Retail banking serves individual consumers with deposits and loans.")])
    before = runtime.stats.summary()["questions"]
    pipe.ask("what is retail banking")
    assert runtime.stats.summary()["questions"] == before + 1

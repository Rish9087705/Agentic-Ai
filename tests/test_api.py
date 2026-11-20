import json

import pytest

import config
from core.document import Document
from core.pipeline import Pipeline

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")


def _events(text):
    out, ev = [], None
    for line in text.split("\n"):
        if line.startswith("event: "):
            ev = line[7:]
        elif line.startswith("data: ") and ev:
            out.append((ev, json.loads(line[6:])))
            ev = None
    return out


@pytest.fixture
def client(runtime, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from api import server

    monkeypatch.setattr(config, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(server, "SUMMARIES_DIR", tmp_path / "data" / "summaries")
    monkeypatch.setattr(server, "UPLOAD_DIR", tmp_path / "data" / "uploads")
    pipe = Pipeline(runtime)
    pipe.index([Document.from_text("facts.txt", "FCNR stands for Foreign Currency Non-Resident. " * 20)])
    return TestClient(server.create_app(pipe))


def test_info_sources_stats(client):
    info = client.get("/api/info").json()
    assert info["store"]["chunks"] >= 1 and "downloads" in info and "stats" in info
    assert info["llm"]["state"] in ("loaded", "ready", "not downloaded", "downloading")
    sources = client.get("/api/sources").json()
    assert sources[0]["source"] == "facts.txt" and "renderable" in sources[0]
    assert "recent" in client.get("/api/stats").json()


def test_ask_stream_and_sessions(client):
    r = client.post("/api/ask", json={"question": "What does FCNR stand for?", "history": [], "top_k": 2})
    events = _events(r.text)
    kinds = [e for e, _ in events]
    assert "sources" in kinds and "token" in kinds and kinds[-1] == "done"
    assert any(e == "status" and d["stage"] == "writing" for e, d in events)
    done = dict(events)["done"]
    assert done["answer"].startswith("summary-") and done["session_id"]

    sid = done["session_id"]
    s = client.get(f"/api/sessions/{sid}").json()
    assert [m["role"] for m in s["messages"]] == ["user", "assistant"] and s["messages"][1]["sources"]
    assert client.patch(f"/api/sessions/{sid}", json={"title": "FCNR"}).json()["title"] == "FCNR"
    assert client.get("/api/sessions").json()[0]["title"] == "FCNR"
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_file_job_and_summaries(client, tmp_path):
    files = [("files", ("notes.txt", b"Cats purr. Dogs bark. " * 30, "text/plain"))]
    job = client.post("/api/jobs/files", files=files, data={"mode": "summarize"}).json()["job_id"]
    for _ in range(50):
        state = client.get(f"/api/jobs/{job}").json()
        if state["done"]:
            break
    events = _events(client.get(f"/api/jobs/{job}/events").text)
    summary = dict(events)["summary"]
    assert summary["text"].startswith("summary-") and summary["name"]
    listed = client.get("/api/summaries").json()
    assert listed[0]["title"] == "notes.txt" and listed[0]["words"] > 0
    assert client.get(f"/api/summaries/{summary['name']}/download?fmt=html").status_code == 200
    assert client.get(f"/api/summaries/{summary['name']}/download?fmt=exe").status_code == 400
    assert client.delete(f"/api/summaries/{summary['name']}").status_code == 200
    assert client.get("/api/summaries").json() == []


def test_page_404_and_delete_source(client):
    assert client.get("/api/page", params={"source": "facts.txt", "page": 1}).status_code == 404
    assert client.delete("/api/sources/facts.txt").json()["removed"] == 1

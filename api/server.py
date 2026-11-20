"""
FastAPI backend for the web UI. Serves the built React app from web/dist and
exposes the pipelines as JSON + Server-Sent Events.

    python main.py serve            # http://127.0.0.1:8000
"""
import asyncio
import json
import logging
import queue
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from core.pipeline import Pipeline
from loaders.page_render import render_page
from models import model_catalog

log = logging.getLogger("server")

WEB_DIST = config.BASE_DIR / "web" / "dist"
UPLOAD_DIR = config.DATA_DIR / "uploads"
SUMMARIES_DIR = config.DATA_DIR / "summaries"


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class Job:
    """A background pipeline run whose events are streamed to the browser."""

    def __init__(self):
        self.id = uuid.uuid4().hex[:12]
        self.events: "queue.Queue[Optional[str]]" = queue.Queue()
        self.history: List[str] = []  # replayed to late subscribers
        self.done = False
        self.created = time.time()

    def emit(self, event: str, data):
        msg = _sse(event, data)
        self.history.append(msg)
        self.events.put(msg)

    def finish(self):
        self.done = True
        self.events.put(None)


class AskRequest(BaseModel):
    question: str
    history: List[Dict[str, str]] = []
    top_k: Optional[int] = None
    source: Optional[str] = None
    session_id: Optional[str] = None


class UrlRequest(BaseModel):
    url: str
    mode: str = "summarize"


class SpeakRequest(BaseModel):
    text: str


class SessionRequest(BaseModel):
    title: Optional[str] = None


async def _stream_queue(q: "queue.Queue[Optional[str]]"):
    loop = asyncio.get_event_loop()
    while True:
        msg = await loop.run_in_executor(None, q.get)
        if msg is None:
            return
        yield msg


_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def create_app(pipeline: Pipeline = None) -> FastAPI:
    app = FastAPI(title="Agentic AI", version="3.1")
    pipe = pipeline or Pipeline()
    store = pipe.runtime.store
    jobs: Dict[str, Job] = {}
    gpu_lock = threading.Lock()  # one LLM-heavy task at a time

    def renderable(source: str) -> bool:
        meta = store.document_meta(source)
        return bool(meta.get("original")) and Path(meta["original"]).exists()

    # ------------------------------------------------------------------
    # info
    # ------------------------------------------------------------------
    @app.get("/api/info")
    def info():
        hw = pipe.runtime.hw
        try:
            p = model_catalog.plan(hw)
            plan = {"model": p.spec.key if p.spec else p.path.name, "ctx": p.n_ctx,
                    "gpu_layers": "all" if p.n_gpu_layers == -1 else p.n_gpu_layers, "reason": p.reason,
                    "downloaded": bool(p.spec and model_catalog.is_downloaded(p.spec)) or not p.spec}
        except Exception as e:
            plan = {"model": None, "reason": str(e), "downloaded": False, "ctx": None, "gpu_layers": None}
        loaded = pipe.runtime.is_loaded("llm")
        reranker = pipe.runtime.reranker if pipe.runtime.is_loaded("reranker") else None
        label = model_catalog.pretty_name(plan["model"]) if plan.get("model") else None
        if loaded:
            desc = pipe.runtime.llm.description
            label = model_catalog.pretty_name(desc.split(" | ")[0]) if " | " in desc else desc
        downloads = model_catalog.download_progress()
        state = "loaded" if loaded else ("downloading" if downloads else ("ready" if plan.get("downloaded") else "not downloaded"))
        return {
            "hardware": {"os": hw.os, "cpu": f"{hw.cpu_physical} cores / {hw.cpu_logical} threads",
                         "ram_total_gb": hw.ram_total_gb, "ram_available_gb": hw.ram_available_gb,
                         "gpu_name": hw.gpu_name, "gpu_backend": hw.gpu_backend, "vram_total_gb": hw.vram_total_gb},
            "llm": {"loaded": loaded, "description": pipe.runtime.llm.description if loaded else None, "plan": plan,
                    "label": label, "state": state},
            "embedding_model": config.EMBEDDING_MODEL,
            "reranker": reranker.model_name if reranker else (config.RERANK_MODEL or None),
            "store": store.stats(),
            "downloads": downloads,
            "stats": pipe.runtime.stats.summary(),
        }

    @app.get("/api/stats")
    def stats():
        st = pipe.runtime.stats
        return {"recent": st.recent_events(60), "totals": st.summary()}

    @app.get("/api/sources")
    def sources():
        return [dict(s, renderable=renderable(s["source"])) for s in store.sources()]

    @app.delete("/api/sources/{source}")
    def delete_source(source: str):
        return {"removed": store.delete_source(source)}

    # ------------------------------------------------------------------
    # jobs
    # ------------------------------------------------------------------
    def run_job(job: Job, load_docs, mode: str):
        def status(stage, message):
            job.emit("status", {"stage": stage, "message": message})

        try:
            with gpu_lock:
                status("loading", "Loading input...")
                docs = load_docs()
                if not docs:
                    raise ValueError("No text could be extracted from the input.")
                if mode == "index":
                    res = pipe.index(docs, status)
                    status("done", "Indexed.")
                    job.emit("summary", {"text": "", "name": None, "metrics": {"chunks": len(res.chunks)}, "timings": {},
                                         "path": None, "documents": res.documents, "cached": False})
                else:
                    res = pipe.summarize(docs, status, on_token=lambda t: job.emit("token", {"text": t}))
                    job.emit("summary", {"text": res.text, "name": res.path.stem if res.path else None,
                                         "metrics": res.metrics, "timings": res.timings,
                                         "path": str(res.path) if res.path else None, "documents": res.documents,
                                         "cached": res.cached})
        except Exception as e:
            log.exception("job %s failed", job.id)
            job.emit("error", {"message": str(e)})
        finally:
            job.emit("done", {})
            job.finish()

    def start(load_docs, mode: str) -> dict:
        job = Job()
        jobs[job.id] = job
        for old in [j for j in jobs.values() if j.done and time.time() - j.created > 3600]:
            jobs.pop(old.id, None)
        threading.Thread(target=run_job, args=(job, load_docs, mode), daemon=True).start()
        return {"job_id": job.id}

    @app.post("/api/jobs/files")
    async def job_files(files: List[UploadFile] = File(...), mode: str = Form("summarize")):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        batch = UPLOAD_DIR / uuid.uuid4().hex[:8]
        batch.mkdir()
        paths = []
        for f in files:
            dest = batch / Path(f.filename or "upload").name
            with open(dest, "wb") as out:
                shutil.copyfileobj(f.file, out)
            paths.append(str(dest))

        def load():
            try:
                return pipe.ingestion.load_multiple(paths)
            finally:
                # originals worth keeping (PDF pages) are copied by the pipeline during indexing
                threading.Timer(600, lambda: shutil.rmtree(batch, ignore_errors=True)).start()

        return start(load, mode)

    @app.post("/api/jobs/youtube")
    def job_youtube(req: UrlRequest):
        return start(lambda: [pipe.ingestion.load_youtube(req.url)], req.mode)

    @app.post("/api/jobs/url")
    def job_url(req: UrlRequest):
        return start(lambda: [pipe.ingestion.load_url(req.url)], req.mode)

    @app.get("/api/jobs/{job_id}")
    def job_state(job_id: str):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Unknown job")
        return {"job_id": job.id, "done": job.done, "events": len(job.history)}

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Unknown job")

        async def stream():
            for msg in list(job.history):
                yield msg
            if job.done:
                return
            async for msg in _stream_queue(job.events):
                yield msg

        return StreamingResponse(stream(), media_type="text/event-stream", headers=_SSE_HEADERS)

    # ------------------------------------------------------------------
    # ask + sessions
    # ------------------------------------------------------------------
    def _source_payload(hits):
        return [{"n": i + 1, "source": h["source"], "chunk_index": h["chunk_index"],
                 "page": (h.get("metadata") or {}).get("page"),
                 "page_unit": (h.get("metadata") or {}).get("page_unit", "p."),
                 "text": h["text"], "similarity": round(h.get("similarity", 0.0), 3),
                 "renderable": renderable(h["source"])}
                for i, h in enumerate(hits)]

    @app.post("/api/ask")
    async def ask(req: AskRequest):
        q: "queue.Queue[Optional[str]]" = queue.Queue()
        history = [(h.get("question", ""), h.get("answer", "")) for h in req.history]
        session_id = req.session_id
        if session_id and not store.get_session(session_id):
            session_id = None

        def work():
            nonlocal session_id
            t0 = time.perf_counter()
            sources_payload = []
            try:
                q.put(_sse("status", {"stage": "searching", "message": "Searching your documents…"}))
                with gpu_lock:
                    first = [True]

                    def on_sources(hits):
                        sources_payload.extend(_source_payload(hits))
                        q.put(_sse("sources", sources_payload))
                        q.put(_sse("status", {"stage": "reading", "message": f"Reading {len(hits)} passages…"}))

                    def on_token(t):
                        if first[0]:
                            first[0] = False
                            q.put(_sse("status", {"stage": "writing", "message": "Writing answer…"}))
                        q.put(_sse("token", {"text": t}))

                    answer, _ = pipe.ask(req.question, history=history, top_k=req.top_k or config.TOP_K,
                                         source=req.source, on_token=on_token, on_sources=on_sources)
                elapsed = round(time.perf_counter() - t0, 2)
                if session_id is None:
                    session_id = store.create_session(req.question[:60])["id"]
                now = time.time()
                store.append_session(session_id, [
                    {"role": "user", "content": req.question, "ts": now},
                    {"role": "assistant", "content": answer, "sources": sources_payload, "ts": now},
                ])
                q.put(_sse("done", {"answer": answer, "elapsed_s": elapsed, "session_id": session_id,
                                    "tok_s": pipe.runtime.stats.last_tok_s}))
            except Exception as e:
                log.exception("ask failed")
                q.put(_sse("error", {"message": str(e)}))
            finally:
                q.put(None)

        threading.Thread(target=work, daemon=True).start()
        return StreamingResponse(_stream_queue(q), media_type="text/event-stream", headers=_SSE_HEADERS)

    @app.get("/api/sessions")
    def list_sessions():
        return store.list_sessions()

    @app.post("/api/sessions")
    def create_session(req: SessionRequest):
        return store.create_session(req.title or "New chat")

    @app.get("/api/sessions/{sid}")
    def get_session(sid: str):
        s = store.get_session(sid)
        if not s:
            raise HTTPException(404, "Unknown session")
        return s

    @app.patch("/api/sessions/{sid}")
    def rename_session(sid: str, req: SessionRequest):
        if not req.title or not store.rename_session(sid, req.title.strip()[:120]):
            raise HTTPException(404, "Unknown session")
        return {"id": sid, "title": req.title.strip()[:120]}

    @app.delete("/api/sessions/{sid}")
    def delete_session(sid: str):
        if not store.delete_session(sid):
            raise HTTPException(404, "Unknown session")
        return {"deleted": sid}

    # ------------------------------------------------------------------
    # page viewer, summaries, speech
    # ------------------------------------------------------------------
    @app.get("/api/page")
    def page(source: str, page: int, q: str = ""):
        meta = store.document_meta(source)
        png = render_page(meta.get("original", ""), page, q) if meta.get("original") else None
        if not png:
            raise HTTPException(404, "Page preview unavailable for this source")
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/summaries")
    def list_summaries():
        if not SUMMARIES_DIR.exists():
            return []
        files = sorted(SUMMARIES_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
        out = []
        for p in files[:100]:
            item = {"name": p.stem, "created_at": p.stat().st_mtime, "path": str(p), "title": p.stem, "sources": []}
            meta = p.with_suffix(".json")
            if meta.exists():
                try:
                    record = json.loads(meta.read_text(encoding="utf-8"))
                    srcs = [x.get("source", "") for x in record.get("sources", [])]
                    if srcs:
                        item["sources"] = srcs
                        item["title"] = srcs[0] + (f" + {len(srcs) - 1} more" if len(srcs) > 1 else "")
                    item["words"] = sum(x.get("words", 0) for x in record.get("sources", []))
                    item["model"] = record.get("model")
                except (OSError, ValueError):
                    pass
            out.append(item)
        return out

    @app.delete("/api/summaries/{name}")
    def delete_summary(name: str):
        stem = Path(name).name
        removed = 0
        for ext in (".md", ".json", ".html"):
            path = SUMMARIES_DIR / f"{stem}{ext}"
            if path.exists():
                path.unlink()
                removed += 1
        if not removed:
            raise HTTPException(404, "Unknown summary")
        return {"deleted": stem}

    @app.get("/api/summaries/{name}")
    def get_summary(name: str):
        path = SUMMARIES_DIR / f"{Path(name).name}.md"
        if not path.exists():
            raise HTTPException(404, "Unknown summary")
        return {"name": name, "markdown": path.read_text(encoding="utf-8")}

    @app.get("/api/summaries/{name}/download")
    def download_summary(name: str, fmt: str = "md"):
        if fmt not in ("md", "json", "html"):
            raise HTTPException(400, "fmt must be md, json or html")
        path = SUMMARIES_DIR / f"{Path(name).name}.{fmt}"
        if not path.exists():
            raise HTTPException(404, "Unknown summary")
        media = {"md": "text/markdown", "json": "application/json", "html": "text/html"}[fmt]
        return FileResponse(path, media_type=media, filename=path.name)

    @app.post("/api/speak")
    def speak(req: SpeakRequest):
        data = pipe.runtime.tts.synthesize_wav(req.text[:5000])
        if not data:
            raise HTTPException(501, "No text-to-speech engine available")
        return Response(content=data, media_type="audio/wav")

    # ------------------------------------------------------------------
    # static React app
    # ------------------------------------------------------------------
    if (WEB_DIST / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            candidate = WEB_DIST / path
            if path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(WEB_DIST / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def no_ui():
            return {"message": "Web UI not built. Run: cd web && npm install && npm run build"}

    return app


SERVER_FILE = config.DATA_DIR / "server.json"


def serve(host: str = None, port: int = None, pipeline: Pipeline = None):
    import atexit
    import os

    import uvicorn

    host, port = host or config.HOST, port or config.PORT
    app = create_app(pipeline)
    # Let CLI commands in other terminals find this server (whatever port it runs on).
    try:
        SERVER_FILE.parent.mkdir(parents=True, exist_ok=True)
        SERVER_FILE.write_text(json.dumps({"host": host, "port": port, "pid": os.getpid()}))
        atexit.register(lambda: SERVER_FILE.unlink(missing_ok=True))
    except OSError:
        pass
    print(f"\nWeb UI: http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")

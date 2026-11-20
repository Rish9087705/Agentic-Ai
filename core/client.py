"""
Thin client for a running `python main.py serve` instance.

The CLI uses it automatically when the server is up, so questions and
summaries reuse the already-loaded models instead of paying the load time
on every command.
"""
import json
import mimetypes
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import config


def _parse_sse(resp) -> Iterator[Tuple[str, dict]]:
    event = None
    for raw in resp:
        line = raw.decode("utf-8", errors="ignore").rstrip("\n")
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: ") and event:
            try:
                yield event, json.loads(line[6:])
            except json.JSONDecodeError:
                pass
            event = None


class RemoteClient:
    def __init__(self, host: str = None, port: int = None):
        host = host or config.HOST
        if host == "0.0.0.0":
            host = "127.0.0.1"
        self.base = f"http://{host}:{port or config.PORT}"

    @classmethod
    def if_running(cls) -> Optional["RemoteClient"]:
        """The server this app started (data/server.json), else the configured host/port, else None."""
        candidates = []
        registry = config.DATA_DIR / "server.json"
        try:
            info = json.loads(registry.read_text())
            candidates.append(cls(info.get("host"), int(info.get("port"))))
        except (OSError, ValueError, TypeError):
            pass
        candidates.append(cls())
        for c in candidates:
            try:
                with urllib.request.urlopen(f"{c.base}/api/info", timeout=0.5) as r:
                    if r.status == 200:
                        return c
            except Exception:
                continue
        try:
            registry.unlink(missing_ok=True)  # stale entry from a server that died
        except OSError:
            pass
        return None

    def _json(self, path: str, body: dict = None, method: str = None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method or ("POST" if data else "GET"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)

    # -- ask ----------------------------------------------------------------
    def ask(self, question: str, history: List[Tuple[str, str]] = None, top_k: int = None, source: str = None,
            on_token: Callable[[str], None] = None) -> Tuple[str, List[Dict]]:
        body = {"question": question, "history": [{"question": q, "answer": a} for q, a in (history or [])],
                "top_k": top_k, "source": source}
        req = urllib.request.Request(f"{self.base}/api/ask", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        answer, sources = "", []
        with urllib.request.urlopen(req, timeout=900) as resp:
            for event, data in _parse_sse(resp):
                if event == "token":
                    answer += data["text"]
                    if on_token:
                        on_token(data["text"])
                elif event == "sources":
                    sources = [{"source": s["source"], "chunk_index": s["chunk_index"], "similarity": s["similarity"],
                                "metadata": {"page": s.get("page"), "page_unit": s.get("page_unit", "p.")}}
                               for s in data]
                elif event == "done":
                    answer = data.get("answer") or answer
                elif event == "error":
                    raise RuntimeError(data.get("message", "server error"))
        return answer.strip(), sources

    # -- jobs -----------------------------------------------------------------
    def summarize_files(self, paths: List[str], mode: str = "summarize", status=None, on_token=None) -> dict:
        boundary = uuid.uuid4().hex
        body = bytearray()
        for p in paths:
            p = Path(p)
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{p.name}\"\r\n"
                     f"Content-Type: {ctype}\r\n\r\n").encode()
            body += p.read_bytes() + b"\r\n"
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"mode\"\r\n\r\n{mode}\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(f"{self.base}/api/jobs/files", data=bytes(body),
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=600) as r:
            job_id = json.load(r)["job_id"]
        return self._follow(job_id, status, on_token)

    def summarize_url(self, url: str, mode: str = "summarize", status=None, on_token=None) -> dict:
        from agents.ingestion_agent import is_youtube_url

        path = "/api/jobs/youtube" if is_youtube_url(url) else "/api/jobs/url"
        job_id = self._json(path, {"url": url, "mode": mode})["job_id"]
        return self._follow(job_id, status, on_token)

    def _follow(self, job_id: str, status, on_token) -> dict:
        result = {}
        with urllib.request.urlopen(f"{self.base}/api/jobs/{job_id}/events", timeout=3600) as resp:
            for event, data in _parse_sse(resp):
                if event == "status" and status:
                    status(data["stage"], data["message"])
                elif event == "token" and on_token:
                    on_token(data["text"])
                elif event == "summary":
                    result = data
                elif event == "error":
                    raise RuntimeError(data.get("message", "server error"))
                elif event == "done":
                    break
        return result

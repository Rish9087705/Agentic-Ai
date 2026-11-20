import logging
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List
from urllib.parse import urlparse

import config
from agents.base_agent import BaseAgent
from core.document import Document
from loaders.file_loader import AUDIO_EXTENSIONS, FileLoader, expand_inputs, html_to_text, normalize_path
from loaders.youtube_loader import YouTubeLoader
from utils.helpers import clean_text

log = logging.getLogger("ingestion")

_YOUTUBE_HOSTS = ("youtube.com", "youtu.be", "youtube-nocookie.com")


def is_youtube_url(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return any(host == h or host.endswith("." + h) for h in _YOUTUBE_HOSTS)


class IngestionAgent(BaseAgent):
    """Extracts text from files, folders, audio, web pages and YouTube videos."""

    def __init__(self, runtime):
        super().__init__("ingestion", runtime)
        self.file_loader = FileLoader()
        self.yt = YouTubeLoader()

    # -- files ---------------------------------------------------------------
    def load_single(self, path: str) -> Document:
        print(f"[ingestion] Loading: {path}")
        return self.load_file(normalize_path(path))

    def load_file(self, path: Path) -> Document:
        if path.suffix.lower() in AUDIO_EXTENSIONS:
            return self.load_audio(path)
        return self.file_loader.load_document(path)

    def load_multiple(self, paths: List[str]) -> List[Document]:
        """Load many files (or folders / globs) in parallel; audio is transcribed sequentially."""
        files = expand_inputs(paths)
        if not files:
            return []
        print(f"[ingestion] Loading {len(files)} file(s)...")
        audio = [f for f in files if f.suffix.lower() in AUDIO_EXTENSIONS]
        others = [f for f in files if f not in audio]

        def load(f: Path):
            try:
                return self.file_loader.load_document(f)
            except Exception as e:
                print(f"[warn] Skipping {f}: {e}")
                return None

        docs = []
        if others:
            with ThreadPoolExecutor(max_workers=min(8, len(others))) as pool:
                docs = [d for d in pool.map(load, others) if d is not None]
        for f in audio:  # one model on the GPU at a time
            try:
                docs.append(self.load_audio(f))
            except Exception as e:
                print(f"[warn] Skipping {f}: {e}")
        return [d for d in docs if d.text.strip()]

    # -- audio ---------------------------------------------------------------
    def load_audio(self, path: Path) -> Document:
        from rag.vector_store import sha256

        key = sha256(f"{path.resolve()}:{path.stat().st_size}:{int(path.stat().st_mtime)}")[:16]
        cache = config.TRANSCRIPT_CACHE_DIR / f"audio_{key}.txt"
        if cache.exists():
            print(f"[ingestion] Using cached transcript for: {path.name}")
            text = cache.read_text(encoding="utf-8")
        else:
            print(f"[ingestion] Transcribing: {path.name}")
            text = self.runtime.transcriber.transcribe(str(path))
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(text, encoding="utf-8")
        return Document.from_text(path.name, clean_text(text), kind="audio", meta={"path": str(path)})

    # -- web -----------------------------------------------------------------
    def load_url(self, url: str) -> Document:
        if is_youtube_url(url):
            return self.load_youtube(url)
        print(f"[ingestion] Fetching: {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (agentic-ai)"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            ctype = resp.headers.get("Content-Type", "")
            data = resp.read()
        name = Path(urlparse(url).path).name or urlparse(url).netloc
        if "pdf" in ctype or name.lower().endswith(".pdf"):
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(data)
            doc = self.file_loader.load_document(tmp.name)
            Path(tmp.name).unlink(missing_ok=True)
            doc.source, doc.kind, doc.meta = name, "url", {"url": url}
            return doc
        charset = "utf-8"
        if "charset=" in ctype:
            charset = ctype.split("charset=")[-1].split(";")[0].strip()
        html = data.decode(charset, errors="replace")
        title, text = html_to_text(html) if "html" in ctype or "<html" in html[:2000].lower() else ("", html)
        return Document.from_text(title or name or url, clean_text(text), kind="url", meta={"url": url})

    # -- youtube -------------------------------------------------------------
    def load_youtube(self, url: str) -> Document:
        """Captions are used when available; results are cached per video id."""
        info = self.yt.info(url)
        vid, title = info.get("id", "video"), info.get("title") or url
        cache = config.TRANSCRIPT_CACHE_DIR / f"{vid}.txt"
        if cache.exists():
            print(f"[ingestion] Using cached transcript for: {title}")
            text = cache.read_text(encoding="utf-8")
        else:
            text = self.yt.captions(info) if config.YOUTUBE_PREFER_CAPTIONS else None
            if text:
                print(f"[ingestion] Using YouTube captions for: {title}")
            else:
                print(f"[ingestion] Downloading audio: {title}")
                audio_path, _ = self.yt.download_audio(url)
                print("[ingestion] Transcribing audio...")
                text = self.runtime.transcriber.transcribe(audio_path)
                Path(audio_path).unlink(missing_ok=True)  # transcript is cached; audio not needed
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(text, encoding="utf-8")
        return Document.from_text(title, clean_text(text), kind="youtube", meta={"url": url, "video_id": vid})

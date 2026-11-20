"""
YouTube ingestion.

1. Use the video's own captions when available (no download, no GPU, seconds).
2. Otherwise download the audio track only (no re-encoding) for transcription.
"""
import json
import logging
import re
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import config

log = logging.getLogger("youtube")

_LANG_PREF = ("en", "en-US", "en-GB", "en-orig")


class YouTubeLoader:
    def __init__(self, out_dir: Path = None):
        self.out_dir = Path(out_dir or config.YOUTUBE_DIR)

    def _ydl(self, **extra):
        import yt_dlp

        opts = {"quiet": True, "no_warnings": True, "noplaylist": True, **extra}
        return yt_dlp.YoutubeDL(opts)

    def info(self, url: str) -> dict:
        with self._ydl() as ydl:
            return ydl.extract_info(url, download=False)

    def captions(self, info: dict) -> Optional[str]:
        """Return caption text (manual preferred over auto-generated), or None."""
        for key in ("subtitles", "automatic_captions"):
            tracks = info.get(key) or {}
            lang = next((l for l in _LANG_PREF if l in tracks), None)
            if lang is None and key == "subtitles" and tracks:
                lang = next(iter(tracks))  # any manual track beats auto-English
            if lang is None:
                continue
            fmt = next((t for t in tracks[lang] if t.get("ext") == "json3"), None)
            if not fmt:
                continue
            try:
                with urllib.request.urlopen(fmt["url"], timeout=30) as r:
                    data = json.load(r)
            except Exception as e:
                log.debug("caption download failed: %s", e)
                continue
            lines = []
            for ev in data.get("events", []):
                text = "".join(seg.get("utf8", "") for seg in ev.get("segs", []) or []).strip()
                if text and text != "\n":
                    lines.append(text)
            text = re.sub(r"\s+", " ", " ".join(lines)).strip()
            if len(text) > 50:
                log.info("Using %s captions (%s)", "manual" if key == "subtitles" else "auto-generated", lang)
                return text
        return None

    def download_audio(self, url: str) -> Tuple[str, dict]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        opts = {
            # m4a/webm audio is decoded directly by faster-whisper; no ffmpeg conversion needed
            "format": "bestaudio[ext=m4a]/bestaudio/best",
            "outtmpl": str(self.out_dir / "%(id)s.%(ext)s"),
        }
        with self._ydl(**opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = Path(ydl.prepare_filename(info))
        if not path.exists():
            matches = list(self.out_dir.glob(f"{info['id']}.*"))
            if not matches:
                raise RuntimeError("Failed to download audio")
            path = matches[0]
        return str(path), info

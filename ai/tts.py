"""
Text-to-speech.

    piper    - neural, fully offline, natural voices (voice downloaded once, ~60 MB)
    pyttsx3  - system voices (SAPI5 / NSSpeech / espeak)
    OS tools - `say`, `espeak-ng`, PowerShell, as a last resort
"""
import io
import logging
import platform
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Optional

import config

log = logging.getLogger("tts")

_PIPER_VOICES_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


def _piper_voice_path(name: str) -> Path:
    # en_US-lessac-medium -> en/en_US/lessac/medium/en_US-lessac-medium.onnx
    lang_region, speaker, quality = name.split("-", 2)
    lang = lang_region.split("_")[0]
    return config.MODELS_DIR / "voices" / f"{name}.onnx", f"{lang}/{lang_region}/{speaker}/{quality}/{name}.onnx"


class PiperTTS:
    def __init__(self, voice: str = None):
        from piper import PiperVoice

        from models.model_catalog import download_with_resume

        name = voice or config.PIPER_VOICE
        path, remote = _piper_voice_path(name)
        if not path.exists() or not path.with_suffix(".onnx.json").exists():
            print(f"[tts] Downloading Piper voice {name} (one time)...")
            path.parent.mkdir(parents=True, exist_ok=True)
            download_with_resume(f"{_PIPER_VOICES_URL}/{remote}", path, expected_min_bytes=1_000_000)
            download_with_resume(f"{_PIPER_VOICES_URL}/{remote}.json", path.with_suffix(".onnx.json"))
        self.voice = PiperVoice.load(str(path))
        self.name = name

    def synthesize_wav(self, text: str) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            self.voice.synthesize_wav(text, wav)
        return buf.getvalue()


def play_wav(data: bytes) -> bool:
    """Play WAV bytes with whatever the OS offers. Returns False if nothing could play."""
    if sys.platform == "win32":
        import winsound

        winsound.PlaySound(data, winsound.SND_MEMORY)
        return True
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(data)
        path = f.name
    try:
        for cmd in (["afplay"], ["paplay"], ["aplay", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]):
            if shutil.which(cmd[0]):
                subprocess.run(cmd + [path], check=False)
                return True
        return False
    finally:
        Path(path).unlink(missing_ok=True)


class TTS:
    """Picks the best available engine; every method degrades gracefully."""

    def __init__(self):
        self.piper: Optional[PiperTTS] = None
        self.engine = None
        wanted = config.TTS_ENGINE
        if wanted in ("auto", "piper"):
            try:
                self.piper = PiperTTS()
            except Exception as e:
                log.info("Piper TTS unavailable (%s); using system voices.", e)
        if self.piper is None and wanted in ("auto", "pyttsx3"):
            try:
                import pyttsx3

                self.engine = pyttsx3.init()
                self.engine.setProperty("rate", config.TTS_RATE)
                self.engine.setProperty("volume", config.TTS_VOLUME)
                if config.TTS_VOICE:
                    for v in self.engine.getProperty("voices") or []:
                        if config.TTS_VOICE.lower() in (v.name or "").lower():
                            self.engine.setProperty("voice", v.id)
                            break
            except Exception as e:
                log.debug("pyttsx3 unavailable: %s", e)

    @property
    def name(self) -> Optional[str]:
        if self.piper:
            return f"piper:{self.piper.name}"
        return "pyttsx3" if self.engine else None

    def synthesize_wav(self, text: str) -> Optional[bytes]:
        """WAV bytes for the web UI; None if no engine can produce audio."""
        if not text.strip():
            return None
        if self.piper:
            return self.piper.synthesize_wav(text)
        if self.engine:
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    path = f.name
                self.engine.save_to_file(text, path)
                self.engine.runAndWait()
                data = Path(path).read_bytes()
                Path(path).unlink(missing_ok=True)
                return data or None
            except Exception as e:
                log.debug("pyttsx3 save failed: %s", e)
        return None

    def _fallback_cmd(self, text: str):
        system = platform.system()
        if system == "Darwin" and shutil.which("say"):
            return ["say", "-r", str(config.TTS_RATE), text]
        for exe in ("espeak-ng", "espeak", "spd-say"):
            if shutil.which(exe):
                return [exe, text] if exe == "spd-say" else [exe, "-s", str(config.TTS_RATE), text]
        if system == "Windows":
            ps = ("Add-Type -AssemblyName System.Speech; "
                  "(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak([Console]::In.ReadToEnd())")
            return ["powershell", "-NoProfile", "-Command", ps]
        return None

    def speak(self, text: str):
        if not text.strip():
            return
        if self.piper:
            try:
                if play_wav(self.piper.synthesize_wav(text)):
                    return
            except Exception as e:
                log.debug("piper playback failed: %s", e)
        if self.engine is not None:
            try:
                self.engine.say(text)
                self.engine.runAndWait()
                return
            except Exception as e:
                log.debug("pyttsx3 failed: %s", e)
        cmd = self._fallback_cmd(text)
        if cmd is None:
            print("[tts] No speech engine found. Install espeak-ng (Linux) or use macOS/Windows built-in voices.")
            return
        stdin = text if cmd[0] == "powershell" else None
        subprocess.run(cmd, input=stdin, text=True, check=False)

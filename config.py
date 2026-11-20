"""
Central configuration.

Every value can be overridden with an environment variable or a `.env` file
next to this module. The special value "auto" means the setting is resolved at
runtime from the detected hardware (see core/hardware.py).
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional
    load_dotenv = None

import sys

FROZEN = bool(getattr(sys, "frozen", False))  # running from a PyInstaller bundle
# Code / bundled resources (web/dist, tests/eval): the source tree, or the unpacked bundle.
BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) if FROZEN else Path(__file__).resolve().parent


def _user_data_dir() -> Path:
    """Per-user, writable location for models, index, summaries and logs when installed system-wide."""
    if sys.platform == "win32":
        root = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return root / "AgenticAI"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "AgenticAI"
    return Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "agentic-ai"


def _default_data_dir() -> Path:
    if os.getenv("DATA_DIR"):
        return Path(os.path.expanduser(os.getenv("DATA_DIR")))
    if not FROZEN:
        probe = BASE_DIR / "data"
        try:
            probe.mkdir(exist_ok=True)
            if os.access(probe, os.W_OK):
                return probe  # running from a checkout: keep everything next to the code
        except OSError:
            pass
    return _user_data_dir()


DATA_DIR = _default_data_dir()
DATA_DIR.mkdir(parents=True, exist_ok=True)

if load_dotenv:
    load_dotenv(BASE_DIR / ".env")
    load_dotenv(DATA_DIR / ".env")  # installed apps keep their settings next to their data


def _str(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _path(name: str, default: Path) -> Path:
    p = Path(os.path.expanduser(os.getenv(name, str(default))))
    return p if p.is_absolute() else DATA_DIR / p


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------
# auto | cuda | metal | cpu  -- force a device for every component
DEVICE = _str("DEVICE", "auto").lower()

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
# auto | llama_cpp | gpt4all | ollama | openai
LLM_BACKEND = _str("LLM_BACKEND", "auto").lower()
# auto | catalog key (see models/model_catalog.py) | path to a .gguf | ollama model name
LLM_MODEL = _str("LLM_MODEL", "auto")
# 0 = auto (sized to fit memory)
LLM_CONTEXT = _int("LLM_CONTEXT", 0)
# auto | -1 (all layers on GPU) | 0 (CPU only) | N layers
LLM_GPU_LAYERS = _str("LLM_GPU_LAYERS", "auto").lower()
LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.2)
LLM_THREADS = _int("LLM_THREADS", 0)  # 0 = auto
OLLAMA_HOST = _str("OLLAMA_HOST", "http://127.0.0.1:11434")
MODELS_DIR = _path("MODELS_DIR", (BASE_DIR / "models" / "weights") if DATA_DIR == BASE_DIR / "data" else DATA_DIR / "models")
# Stream tokens to the terminal while generating
STREAM_OUTPUT = _bool("STREAM_OUTPUT", True)
# Load models in the background while the menu waits for input
PRELOAD_MODELS = _bool("PRELOAD_MODELS", True)

SUMMARY_MAX_TOKENS = _int("SUMMARY_MAX_TOKENS", 768)
ANSWER_MAX_TOKENS = _int("ANSWER_MAX_TOKENS", 512)
# Upper bound on map-step LLM calls for very long inputs; beyond this the most
# representative chunks are selected first. 0 = auto, -1 = never limit.
SUMMARY_MAX_PARTS = _int("SUMMARY_MAX_PARTS", 0)

# ---------------------------------------------------------------------------
# Embeddings / RAG
# ---------------------------------------------------------------------------
# English: BAAI/bge-small-en-v1.5 (fast). Multilingual: BAAI/bge-m3 (larger, 100+ languages).
EMBEDDING_MODEL = _str("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# Cross-encoder that re-scores the top hits before answering. "" disables it.
# Options: Xenova/ms-marco-MiniLM-L-6-v2 (fast, English), BAAI/bge-reranker-v2-m3 (multilingual)
RERANK_MODEL = _str("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
RERANK_POOL = _int("RERANK_POOL", 20)  # candidates re-scored per question
STORE_DIR = _path("STORE_DIR", DATA_DIR / "rag_store")
CHUNK_SIZE = _int("CHUNK_SIZE", 300)  # words
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 50)  # words
TOP_K = _int("TOP_K", 5)
# Combine vector search with BM25 keyword search (reciprocal rank fusion)
HYBRID_SEARCH = _bool("HYBRID_SEARCH", True)
SHOW_VECTOR_PREVIEW = _bool("SHOW_VECTOR_PREVIEW", False)

# ---------------------------------------------------------------------------
# Speech
# ---------------------------------------------------------------------------
# auto | tiny | base | small | medium | large-v3 | large-v3-turbo
WHISPER_SIZE = _str("WHISPER_SIZE", "auto")
YOUTUBE_DIR = _path("YOUTUBE_DIR", DATA_DIR / "downloads")
TRANSCRIPT_CACHE_DIR = _path("TRANSCRIPT_CACHE_DIR", DATA_DIR / "transcripts")
# Use YouTube captions when available (much faster than transcribing audio)
YOUTUBE_PREFER_CAPTIONS = _bool("YOUTUBE_PREFER_CAPTIONS", True)

# auto | piper (neural, offline) | pyttsx3 (system voices)
TTS_ENGINE = _str("TTS_ENGINE", "auto").lower()
PIPER_VOICE = _str("PIPER_VOICE", "en_US-lessac-medium")
TTS_RATE = _int("TTS_RATE", 170)
TTS_VOLUME = _float("TTS_VOLUME", 1.0)
TTS_VOICE = _str("TTS_VOICE", "")  # substring of a voice name; empty = system default

# Prompt-lookup speculative decoding. Experimental: crashes with some llama-cpp-python builds.
LLM_SPECULATIVE = _bool("LLM_SPECULATIVE", False)
# q8_0 KV cache on CUDA: halves context memory. Off by default: with long prompts some
# builds produce truncated answers (seen with llama-cpp-python 0.3.19 + flash attention).
LLM_KV_Q8 = _bool("LLM_KV_Q8", False)
# OpenAI-compatible server backend (LM Studio, vLLM, llama-server, Ollama's /v1, ...)
OPENAI_BASE_URL = _str("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")
OPENAI_API_KEY = _str("OPENAI_API_KEY", "not-needed")

# Retrieval: rewrite each question into extra search queries with the LLM
MULTI_QUERY = _bool("MULTI_QUERY", True)
# Add the neighbouring chunks of each hit to the context when the window allows
CONTEXT_EXPAND = _bool("CONTEXT_EXPAND", True)
# Keep original files after indexing so pages can be rendered in the web UI
KEEP_ORIGINALS = _bool("KEEP_ORIGINALS", True)

# Web UI
HOST = _str("HOST", "127.0.0.1")
PORT = _int("PORT", 8000)

LOG_LEVEL = _str("LOG_LEVEL", "INFO").upper()

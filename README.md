# Agentic AI — Offline Multi-Agent Summarizer & RAG Assistant

Summarize documents, web pages, audio and YouTube videos, then chat with everything you've indexed — with page-level citations. Runs fully offline on local models, from a **web UI** or the command line.

The app **detects your hardware automatically** (NVIDIA CUDA, Apple Silicon Metal, AMD ROCm, or CPU) and picks the fastest model and settings that fit in memory. Every GPU stage falls back to the CPU on its own if something goes wrong, and when another process already fills the GPU (for example a running `python main.py serve`) a second instance uses the remaining VRAM or the CPU — CLI commands simply route through the running server instead.

## Quick start

```bash
./run.sh                 # Linux / macOS — installs on first run, then starts the menu
run.bat                  # Windows
```

or step by step:

```bash
python install.py          # creates .venv, detects GPU, installs the right builds, builds the web UI
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python main.py serve       # web UI at http://127.0.0.1:8000
python main.py             # interactive terminal menu
```

On first use the app downloads a language model sized for your machine (0.4–5 GB, one time), a small embedding model (~130 MB), a reranker (~90 MB) and, when you first use speech, a Piper voice (~60 MB). Downloads resume automatically after a dropped connection or a restart.

### Web UI

`python main.py serve` then open the printed URL. Drag-and-drop files (or paste a YouTube / web URL), watch the summary stream in, read it aloud, and chat with your documents — citations like **[2]** are clickable, show the exact passage, and open the **rendered PDF page with the passage highlighted**. Chats are saved as sessions (rename, delete, resume); every answer has Copy / Regenerate / Read aloud, questions can be edited and re-sent, and an empty chat suggests questions about your documents. A settings panel (⚙) sets theme, text size, passages per question and reduced motion; a command palette (Ctrl/⌘ K) jumps anywhere; the sidebar collapses to a rail; the status strip shows the device, model, live tokens/s and model-download progress. Works on phones (drawer + bottom sheet). Dark "aurora" theme by default, light theme one click away. Set `HOST=0.0.0.0` in `.env` to reach it from other devices on your network.

While the server runs, every CLI command (`ask`, `summarize`, `youtube`, `url`, `chat`) automatically goes through it, so nothing is loaded twice and answers start instantly.

### Command line

```bash
python main.py summarize report.pdf notes.docx deck.pptx ./folder "papers/*.pdf"
python main.py index ./docs                 # index for RAG without summarizing
python main.py youtube https://youtu.be/... # captions if available, else Whisper
python main.py url https://example.com/post # web page or online PDF
python main.py ask "What is retail banking?"
python main.py chat                         # multi-turn Q&A with page citations
python main.py watch ./inbox                # index new/changed files continuously
python main.py eval                         # score retrieval + answers on a question set
python main.py info | bench                 # hardware, model plan, tokens/s
python main.py forget report.pdf | reset
```

**Inputs**: PDF (scanned pages are OCR'd), DOCX (incl. tables), PPTX (slides + notes), XLSX, EPUB, HTML, Markdown, TXT, CSV, JSON, source code, **images** (OCR), **audio/video** files (transcribed), web URLs, YouTube, folders and glob patterns.

**Outputs**: summaries saved as Markdown, JSON and HTML in `data/summaries/`; several files give per-document summaries plus a combined overview. Summarizing the same document again with the same model is instant (cached).

---

## How hardware is used

| Component | NVIDIA GPU | Apple Silicon | CPU only |
|---|---|---|---|
| LLM (llama.cpp) | all layers on GPU when they fit, q8 KV cache, else partial offload | Metal | physical-core threads |
| Model choice | largest catalog model that fits **entirely** in free VRAM | sized to unified memory | sized to RAM; 7–8B only on ≥24 GB RAM / ≥8 cores |
| Context window | 2k–8k, sized so weights + KV cache fit | same | same |
| Embeddings + reranker (ONNX) | CUDA when ≥1.5 GB VRAM is left after the LLM, else CPU | CPU | CPU |
| Whisper | CUDA float16 (`large-v3-turbo` with ≥5 GB VRAM) | CPU int8 | CPU int8 |
| OCR | RapidOCR (bundled) or Tesseract if installed | same | same |

Model catalog (Q4_K_M GGUF, auto-downloaded):

| Key | Size | Typically chosen for |
|---|---|---|
| `llama3.1-8b` | 4.9 GB | ≥8 GB VRAM or big workstations |
| `qwen2.5-7b` | 4.7 GB | ≥6 GB VRAM |
| `qwen3-4b` / `gemma3-4b` | 2.5 GB | 4–6 GB VRAM, 16 GB RAM laptops |
| `llama3.2-3b` | 2.0 GB | 4 GB VRAM |
| `qwen2.5-1.5b` / `qwen2.5-0.5b` | 1.0 / 0.4 GB | small machines |

`python main.py info` shows what was detected and chosen. Override anything in `.env` (see `.env.example`), e.g. `LLM_MODEL=qwen3-4b` or `LLM_MODEL=/path/to/model.gguf`; `LLM_BACKEND=ollama` uses a running Ollama server and `LLM_BACKEND=openai` any OpenAI-compatible server (LM Studio, vLLM, llama-server).

---

## Architecture

```
main.py (CLI + menu)          api/server.py (FastAPI + SSE)  ──  web/ (React + Vite)
          └────────────┬────────────┘
                core/pipeline.py          index / summarize / ask, shared by every front-end
                core/runtime.py           one lazily-loaded instance of each model, background preload
                core/hardware.py          CPU / RAM / GPU / VRAM detection, CUDA libs from pip wheels
                core/document.py          text as pages → chunk → page citations
agents/
  ingestion_agent.py   files, folders, globs, images, audio, URLs, YouTube (captions → Whisper)
  chunk_agent.py       sentence-aware chunks with overlap + page metadata
  embedding_agent.py   embed + index with content-hash dedupe and embedding cache
  summarization_agent  single pass, or token-budgeted map-reduce with MMR chunk selection
  rag_agent.py         hybrid retrieval → cross-encoder rerank → context sized to window → cited answer
  accuracy_agent.py    semantic similarity, coverage, compression ratio
rag/        embedder (FastEmbed/ONNX), reranker, SQLite + FAISS/NumPy + FTS5 vector store
models/     model catalog + hardware-aware planner, llama.cpp / GPT4All / Ollama backends, resumable downloader
ai/         faster-whisper transcriber, Piper / pyttsx3 TTS
loaders/    file formats, OCR, YouTube
evaluation/ summary metrics, question-set eval
```

### Retrieval
* One SQLite file holds documents, chunks, metadata (page ranges), embeddings, chat sessions and usage stats, so nothing can drift.
* **Multi-query**: the LLM rewrites each question into extra search queries; results are fused (reciprocal rank).
* Hybrid search per query: vector similarity + BM25 keyword matching, then a cross-encoder reranker re-scores the top candidates.
* **Context expansion**: each cited chunk is extended with its neighbours (overlap removed) when the window allows.
* Identical documents are matched by content hash; chunks seen before reuse their embeddings; changing `EMBEDDING_MODEL` re-embeds automatically.
* Multilingual documents: set `EMBEDDING_MODEL=BAAI/bge-m3` and `RERANK_MODEL=BAAI/bge-reranker-v2-m3`.

### Summarization
1. Fits in the context window → one pass.
2. Otherwise map-reduce over token-budgeted sections (recursive reduce).
3. Very long inputs cap the map calls (24 on GPU, 8 on CPU) by selecting the most representative, diverse chunks (MMR). `SUMMARY_MAX_PARTS=-1` processes everything.

### Evaluation
`python main.py eval` scores a question set (`tests/eval/testfile_qa.json`; write your own with `--set`): **retrieval hit rate** (expected keywords in retrieved context, no LLM) and **answer accuracy**. Use it to compare prompts, models or chunk sizes.

---

## Offline use

Everything runs on your machine; no data leaves it. The network is used only for one-time downloads, after which the app is fully usable with the cable unplugged (verified by running it inside a network namespace with no connectivity):

| Downloaded once | Size | When |
|---|---|---|
| Python packages | ~2 GB (GPU) / ~0.8 GB (CPU) | `python install.py` |
| Language model (GGUF) | 0.4–5 GB | first summary / question |
| Embedding + reranker models | ~220 MB | first indexing / question |
| Whisper model | ~0.5 GB (`small`) | first audio or video transcription |
| Piper voice | ~60 MB | first "read aloud" |

OCR models ship inside the `rapidocr-onnxruntime` package. The web UI uses no external fonts, scripts or CDNs. Only the YouTube and web-URL inputs inherently need the internet. To prepare a machine in advance, run `python main.py bench`, transcribe one short audio file and press "read aloud" once while online; copy `models/weights/` and `~/.cache/fastembed`/`~/.cache/huggingface` to move models to another machine.

## Memory safety

The app marks itself as the preferred target of the Linux out-of-memory killer, so if RAM ever runs out the kernel stops *this process* rather than your editor or browser. Model loads are refused with a clear message when free memory is clearly insufficient, a watchdog releases caches when free RAM drops below 1 GB, and the llama.cpp prompt cache is only enabled on machines with plenty of RAM. `python main.py info` shows free RAM; if you run near the limit, pick a smaller model with `LLM_MODEL=qwen2.5-1.5b`.

## Installers (no Python needed on the target machine)

| Platform | Build | Result |
|---|---|---|
| Debian / Ubuntu | `./packaging/build_deb.sh` | `dist/agentic-ai_<version>_amd64.deb` → `sudo apt install ./dist/agentic-ai_*.deb` |
| Windows | `python build_exe.py` then `iscc packaging\installer.iss` (Inno Setup 6) | `dist\AgenticAI-Setup-<version>.exe` with Start-menu / desktop shortcuts and an uninstaller |
| Any | `python build_exe.py` | `dist/agentic-ai/` portable folder (zip it) |

Build on the OS you are targeting from a **CPU** environment (`python install.py --cpu`) so the package stays ~1 GB; on machines with an NVIDIA GPU the installed app still uses it when a CUDA build is present. After installing, run once:

```
agentic-ai setup     # downloads the models (one time; the Windows installer offers this step)
agentic-ai app       # starts the server and opens the web UI; also in the application menu
```

Installed apps keep models, index, summaries, logs and an optional `.env` in a per-user folder: `~/.local/share/agentic-ai` (Linux), `%LOCALAPPDATA%\AgenticAI` (Windows), `~/Library/Application Support/AgenticAI` (macOS); override with `DATA_DIR`. Tagged releases (`v*`) build the `.deb`, the Windows setup `.exe` and portable zips automatically in CI.

## Docker

```bash
docker compose up app          # CPU image (llama.cpp compiled from source during the build)
docker compose up app-gpu      # NVIDIA image (needs the NVIDIA Container Toolkit)
```

## Continuous integration

`.github/workflows/ci.yml` runs the tests on Linux/Windows/macOS, builds the web UI and the Docker image on every push, and attaches PyInstaller bundles to GitHub releases for tags like `v3.1.0`.

## Development

```bash
python -m pytest -q tests      # ~2 s, fake models, no downloads
cd web && npm run dev          # React dev server with /api proxied to :8000
```

Each agent has one responsibility; backends implement a common interface, so new LLMs, embedders, loaders or front-ends slot in without touching the agents.

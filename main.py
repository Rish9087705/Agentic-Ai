"""
Multi-agent local summarizer & RAG assistant.

Interactive menu:   python main.py
Web UI:             python main.py serve
Command line:       python main.py summarize report.pdf notes.docx ./folder
                    python main.py index ./docs
                    python main.py youtube https://youtu.be/...
                    python main.py url https://example.com/article
                    python main.py ask "What is retail banking?"
                    python main.py chat
                    python main.py watch ./inbox
                    python main.py eval
                    python main.py info | bench
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Make imports work no matter which directory the app is started from.
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTP downloads are far more reliable

import config  # noqa: E402

logging.basicConfig(level=getattr(logging, config.LOG_LEVEL, logging.INFO), format="[%(name)s] %(message)s")
try:  # full debug log on disk for troubleshooting (tracebacks are hidden in the terminal)
    from logging.handlers import RotatingFileHandler

    _log_dir = config.DATA_DIR / "logs"
    _log_dir.mkdir(parents=True, exist_ok=True)
    _fh = RotatingFileHandler(_log_dir / "app.log", maxBytes=2_000_000, backupCount=2, encoding="utf-8")
    _fh.setLevel(logging.DEBUG)
    _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
    logging.getLogger().addHandler(_fh)
    logging.getLogger().setLevel(logging.DEBUG)
    for _h in logging.getLogger().handlers:
        if not isinstance(_h, RotatingFileHandler):
            _h.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
except OSError:
    pass
for noisy in ("httpx", "urllib3", "faster_whisper", "fastembed", "faiss", "faiss.loader", "uvicorn", "watchfiles"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

from core.pipeline import Pipeline  # noqa: E402
from loaders.file_loader import expand_inputs  # noqa: E402


def _stream(piece: str):
    sys.stdout.write(piece)
    sys.stdout.flush()


def _status(stage: str, message: str):
    print(f"[{stage}] {message}")


def _ask_yes_no(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:
        return False


class App:
    def __init__(self):
        self.pipeline = Pipeline()
        self.runtime = self.pipeline.runtime
        self.ingestion = self.pipeline.ingestion

    @property
    def on_token(self):
        return _stream if config.STREAM_OUTPUT else None

    # ------------------------------------------------------------------
    def index(self, docs):
        res = self.pipeline.index(docs, _status)
        if config.SHOW_VECTOR_PREVIEW and len(res.vectors):
            print("\n--- VECTOR PREVIEW ---")
            for i, v in enumerate(res.vectors[:3]):
                print(f"[Vec {i + 1}] (len={len(v)}) preview={[round(float(x), 4) for x in v[:8]]}")
        return res

    def process_remote(self, paths=None, url=None, speak: bool = None, mode: str = "summarize"):
        """Run a summarize/index job on the running server (no local model load)."""
        print("\n--- SUMMARY ---\n")
        if url:
            res = self.remote.summarize_url(url, mode, status=_status, on_token=self.on_token)
        else:
            res = self.remote.summarize_files(paths, mode, status=_status, on_token=self.on_token)
        if not config.STREAM_OUTPUT or res.get("cached"):
            print(res.get("text", ""))
        print()
        for d in res.get("documents") or []:
            if "summary" in d:
                print(f"\n## {d['source']}\n{d['summary']}")
        if res.get("path"):
            print(f"\n[saved] {res['path']} (+ .json, .html)")
        print("\n--- METRICS ---")
        for k, v in {**res.get("metrics", {}), **res.get("timings", {})}.items():
            print(f"{k}: {v}")
        if speak is None:
            speak = _ask_yes_no("\nRead summary aloud? (y/N): ")
        if speak and res.get("text"):
            self.runtime.tts.speak(res["text"])
        print("\n=== DONE ===\n")
        return res.get("text")

    def process(self, docs, speak: bool = None):
        docs = [d for d in docs if d.text.strip()]
        if not docs:
            print("[warn] No text extracted.")
            return None
        print("\n--- SUMMARY ---\n")
        res = self.pipeline.summarize(docs, _status, on_token=self.on_token)
        if not config.STREAM_OUTPUT or res.cached:
            print(res.text)
        print()
        if res.documents:
            print("\n--- PER-DOCUMENT SUMMARIES ---")
            for d in res.documents:
                print(f"\n## {d['source']}\n{d['summary']}")
        if res.path:
            print(f"\n[saved] {res.path} (+ .json, .html)")
        print("\n--- METRICS ---")
        for k, v in {**res.metrics, **res.timings}.items():
            print(f"{k}: {v}")
        if speak is None:
            speak = _ask_yes_no("\nRead summary aloud? (y/N): ")
        if speak:
            self.runtime.tts.speak(res.text)
        print("\n=== DONE ===\n")
        return res.text

    @property
    def remote(self):
        """A running `serve` instance, if any: reuses its loaded models instead of loading our own."""
        if not hasattr(self, "_remote"):
            from core.client import RemoteClient

            self._remote = RemoteClient.if_running()
            if self._remote:
                print(f"[client] Using the running server at {self._remote.base}")
        return self._remote

    def ask(self, question: str, history=None, top_k: int = config.TOP_K, source=None):
        from agents.rag_agent import cite_location

        print("\n--- RAG ANSWER ---\n")
        t0 = time.perf_counter()
        if self.remote:
            answer, hits = self.remote.ask(question, history=history, top_k=top_k, source=source, on_token=self.on_token)
        else:
            answer, hits = self.pipeline.ask(question, history=history, top_k=top_k, source=source, on_token=self.on_token)
        if not config.STREAM_OUTPUT or not hits:
            print(answer)
        print()
        if hits:
            print("\nSources:")
            for i, h in enumerate(hits, 1):
                score = f"rerank {h['rerank_score']:.2f}" if "rerank_score" in h else f"similarity {h['similarity']:.2f}"
                print(f"  [{i}] {cite_location(h)} ({score})")
        print(f"({time.perf_counter() - t0:.1f}s)")
        return answer

    def chat(self):
        print("\nChat with your indexed documents. Empty line or 'exit' to return.\n")
        history = []
        while True:
            try:
                q = input("you> ").strip()
            except EOFError:
                return
            if not q or q.lower() in ("exit", "quit", "q"):
                return
            try:
                answer = self.ask(q, history=history)
                history.append((q, answer))
            except KeyboardInterrupt:
                print("\n[interrupted]")

    def info(self):
        from loaders.file_loader import ocr_available
        from models import model_catalog

        hw = self.runtime.hw
        print("\n=== SYSTEM ===")
        print(hw.describe())
        try:
            p = model_catalog.plan(hw)
            name = p.spec.key if p.spec else p.path.name
            layers = "all" if p.n_gpu_layers == -1 else p.n_gpu_layers
            ready = "downloaded" if (p.spec and model_catalog.is_downloaded(p.spec)) or not p.spec else "will download on first use"
            print(f"LLM plan       : {name} | ctx={p.n_ctx} | gpu_layers={layers} | {ready}")
            print(f"                 ({p.reason})")
        except Exception as e:
            print(f"LLM plan       : {e}")
        if self.runtime.is_loaded("llm"):
            print(f"LLM loaded     : {self.runtime.llm.description}")
        print(f"Embeddings     : {config.EMBEDDING_MODEL}")
        print(f"Reranker       : {config.RERANK_MODEL or 'disabled'}")
        print(f"OCR            : {ocr_available() or 'none (install rapidocr-onnxruntime or Tesseract)'}")
        stats = self.runtime.store.stats()
        print(f"RAG store      : {stats['documents']} documents, {stats['chunks']} chunks ({stats['search']})")
        for s in self.runtime.store.sources()[:20]:
            print(f"   - {s['source']} ({s['chunks']} chunks)")
        print()

    def bench(self):
        """Measure LLM load time and generation speed on this machine."""
        print("\n=== BENCHMARK ===")
        print(self.runtime.hw.describe())
        t0 = time.perf_counter()
        llm = self.runtime.llm
        print(f"LLM            : {llm.description}")
        print(f"load time      : {time.perf_counter() - t0:.1f}s")
        llm.generate("Say hi.", max_tokens=4)  # warm-up
        prompt = "Write a 150-word explanation of how photosynthesis works."
        t0 = time.perf_counter()
        out = llm.generate(prompt, max_tokens=200)
        dt = time.perf_counter() - t0
        tokens = llm.count_tokens(out)
        print(f"generation     : {tokens} tokens in {dt:.1f}s = {tokens / dt:.1f} tok/s")
        t0 = time.perf_counter()
        self.runtime.embedder.embed([f"benchmark passage number {i} " * 40 for i in range(64)])
        print(f"embeddings     : 64 passages (~300 words) in {time.perf_counter() - t0:.2f}s on {self.runtime.embedder.device}")
        if self.runtime.reranker:
            t0 = time.perf_counter()
            self.runtime.reranker.rerank("test", [{"text": f"passage {i} " * 60} for i in range(20)], 5)
            print(f"reranker       : 20 passages in {time.perf_counter() - t0:.2f}s on {self.runtime.reranker.device}")
        print()

    def eval(self, with_answers: bool = True, path: str = None):
        from evaluation.evaluate import load_question_set, print_report, run_eval

        qs = load_question_set(Path(path) if path else None)
        src = qs.get("source")
        if src and src not in [s["source"] for s in self.runtime.store.sources()]:
            candidate = config.BASE_DIR / src
            if candidate.exists():
                print(f"[eval] Indexing {src} first...")
                self.index([self.ingestion.load_file(candidate)])
            else:
                print(f"[eval] Source {src!r} is not indexed; index it first.")
                return
        print(f"\n=== EVAL ({len(qs['questions'])} questions) ===  R = retrieved, A = answered\n")
        print_report(run_eval(self.pipeline, qs, with_answers=with_answers))

    def setup(self):
        """One-time setup after installation: download every model so the app works offline afterwards."""
        from models import model_catalog

        hw = self.runtime.hw
        print("\n=== SETUP ===")
        print(hw.describe())
        print(f"Data folder    : {config.DATA_DIR}")
        p = model_catalog.plan(hw)
        print(f"\n[1/5] Language model: {p.spec.key if p.spec else p.path.name}")
        model_catalog.ensure_downloaded(p)
        print("[2/5] Embedding model")
        self.runtime.embedder
        print("[3/5] Reranker")
        self.runtime.reranker
        print("[4/5] Speech model (Whisper)")
        try:
            from faster_whisper import WhisperModel

            from ai.transcriber import _plan

            device, compute, size = _plan(hw)
            WhisperModel(size, device="cpu", compute_type="int8")  # download only; runtime picks the device
        except Exception as e:
            print(f"      skipped: {e}")
        print("[5/5] Voice (Piper)")
        try:
            self.runtime.tts
        except Exception as e:
            print(f"      skipped: {e}")
        print("\nSetup complete. The app now works without an internet connection.")
        print("Start it with: agentic-ai app   (or: python main.py serve)")

    def watch(self, folder: str, interval: float = 10.0, summarize: bool = False):
        """Index (or summarize) new and changed files in a folder until interrupted."""
        root = Path(os.path.expanduser(folder))
        if not root.is_dir():
            raise FileNotFoundError(f"Not a folder: {folder}")
        print(f"[watch] Watching {root} every {interval:.0f}s. Ctrl+C to stop.")
        seen = {}
        while True:
            for f in expand_inputs([str(root)]):
                try:
                    stamp = (f.stat().st_mtime, f.stat().st_size)
                except OSError:
                    continue
                if seen.get(f) == stamp:
                    continue
                seen[f] = stamp
                try:
                    docs = [self.ingestion.load_file(f)]
                    self.process(docs, speak=False) if summarize else self.index(docs)
                except Exception as e:
                    print(f"[watch] {f.name}: {e}")
            time.sleep(interval)


# ----------------------------------------------------------------------
# interactive menu
# ----------------------------------------------------------------------
MENU = """
=== MULTI-AGENT LOCAL SUMMARIZER ({device}) ===

1) Single file (pdf/docx/pptx/xlsx/epub/txt/md/html/images/audio...)
2) Multiple files or a folder
3) YouTube video
4) Ask a question on indexed docs (RAG)
5) Exit
6) Chat with indexed docs (multi-turn)
7) System info / indexed documents
8) Web page URL
9) Open the web UI
"""


def interactive(app: App):
    hw = app.runtime.hw
    device = f"GPU: {hw.gpu_name}" if hw.has_gpu else "CPU"
    app.runtime.preload()

    while True:
        print(MENU.format(device=device))
        try:
            choice = input("Enter choice (1-9): ").strip().lower()
        except EOFError:
            choice = "5"
        try:
            if choice == "1":
                app.process([app.ingestion.load_single(input("\nEnter file path: ").strip())])
            elif choice == "2":
                print("\nEnter file paths, folders or globs (one per line). Type 'done' when finished.")
                paths = []
                while True:
                    p = input("> ").strip()
                    if p.lower() in ("done", ""):
                        if p or paths:
                            break
                        continue
                    paths.append(p)
                app.process(app.ingestion.load_multiple(paths))
            elif choice == "3":
                app.process([app.ingestion.load_youtube(input("\nEnter YouTube URL: ").strip())])
            elif choice == "4":
                q = input("\nEnter your question: ").strip()
                if q:
                    app.ask(q)
            elif choice in ("5", "exit", "quit", "q"):
                print("Goodbye.")
                return
            elif choice == "6":
                app.chat()
            elif choice == "7":
                app.info()
            elif choice == "8":
                app.process([app.ingestion.load_url(input("\nEnter URL: ").strip())])
            elif choice == "9":
                from api.server import serve

                serve(pipeline=app.pipeline)
            else:
                print("Invalid choice.")
        except KeyboardInterrupt:
            print("\n[interrupted] Back to menu.")
        except Exception as e:
            logging.getLogger("app").debug("error", exc_info=True)
            print(f"\n[error] {e}  (details in data/logs/app.log)")


# ----------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description="Offline multi-agent summarizer and RAG assistant.")
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("summarize", help="index + summarize files, folders or globs")
    s.add_argument("paths", nargs="+")
    s.add_argument("--speak", action="store_true", help="read the summary aloud")
    i = sub.add_parser("index", help="index files for RAG without summarizing")
    i.add_argument("paths", nargs="+")
    y = sub.add_parser("youtube", help="summarize a YouTube video")
    y.add_argument("url")
    y.add_argument("--speak", action="store_true")
    u = sub.add_parser("url", help="summarize a web page or online PDF")
    u.add_argument("url")
    u.add_argument("--speak", action="store_true")
    a = sub.add_parser("ask", help="ask a question about indexed documents")
    a.add_argument("question", nargs="+")
    a.add_argument("-k", "--top-k", type=int, default=config.TOP_K)
    a.add_argument("--source", help="restrict to one indexed source")
    sub.add_parser("chat", help="multi-turn chat with indexed documents")
    sub.add_parser("info", help="show hardware, model plan and index contents")
    sub.add_parser("bench", help="measure model load time and tokens/s")
    e = sub.add_parser("eval", help="score retrieval and answers on a question set")
    e.add_argument("--retrieval-only", action="store_true", help="skip answer generation (fast)")
    e.add_argument("--set", help="path to a question-set JSON (default: tests/eval/testfile_qa.json)")
    w = sub.add_parser("watch", help="index new/changed files in a folder continuously")
    w.add_argument("folder")
    w.add_argument("--interval", type=float, default=10.0)
    w.add_argument("--summarize", action="store_true", help="also summarize each new file")
    v = sub.add_parser("serve", help="start the web UI")
    v.add_argument("--host", default=config.HOST)
    v.add_argument("--port", type=int, default=config.PORT)
    d = sub.add_parser("app", help="start the web UI and open it in the browser (desktop launcher)")
    d.add_argument("--port", type=int, default=config.PORT)
    sub.add_parser("setup", help="download all models now (one-time, for offline use)")
    f = sub.add_parser("forget", help="remove a source from the index")
    f.add_argument("source")
    sub.add_parser("reset", help="delete everything from the index")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    app = App()
    try:
        if args.cmd is None:
            print("\n[boot] Initializing offline AI agents...")
            interactive(app)
        elif args.cmd in ("summarize", "index") and app.remote:
            files = [str(p) for p in expand_inputs(args.paths)]
            app.process_remote(paths=files, speak=getattr(args, "speak", False), mode=args.cmd)
        elif args.cmd in ("youtube", "url") and app.remote:
            app.process_remote(url=args.url, speak=args.speak)
        elif args.cmd == "summarize":
            app.process(app.ingestion.load_multiple(args.paths), speak=args.speak)
        elif args.cmd == "index":
            app.index(app.ingestion.load_multiple(args.paths))
        elif args.cmd == "youtube":
            app.process([app.ingestion.load_youtube(args.url)], speak=args.speak)
        elif args.cmd == "url":
            app.process([app.ingestion.load_url(args.url)], speak=args.speak)
        elif args.cmd == "ask":
            app.ask(" ".join(args.question), top_k=args.top_k, source=args.source)
        elif args.cmd == "chat":
            app.chat()
        elif args.cmd == "info":
            app.info()
        elif args.cmd == "bench":
            app.bench()
        elif args.cmd == "eval":
            app.eval(with_answers=not args.retrieval_only, path=args.set)
        elif args.cmd == "watch":
            app.watch(args.folder, args.interval, args.summarize)
        elif args.cmd in ("serve", "app"):
            import threading
            import webbrowser

            from api.server import serve

            url = f"http://127.0.0.1:{args.port}"
            if app.remote and app.remote.base.endswith(f":{args.port}"):
                print(f"A server is already running at {app.remote.base}")
                if args.cmd == "app":
                    webbrowser.open(url)
                return 0
            if args.cmd == "app":
                threading.Timer(1.5, lambda: webbrowser.open(url)).start()
            app.runtime.preload()
            serve(getattr(args, "host", config.HOST), args.port, pipeline=app.pipeline)
        elif args.cmd == "setup":
            app.setup()
        elif args.cmd == "forget":
            n = app.runtime.store.delete_source(args.source)
            print(f"Removed {n} document(s) named {args.source!r}.")
        elif args.cmd == "reset":
            if _ask_yes_no("Delete ALL indexed documents? (y/N): "):
                app.runtime.store.reset()
                print("Index cleared.")
    except KeyboardInterrupt:
        print("\n[interrupted]")
        return 130
    except Exception as e:
        logging.getLogger("app").debug("error", exc_info=True)
        print(f"[error] {e}  (details in data/logs/app.log)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

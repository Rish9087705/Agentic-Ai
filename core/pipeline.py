"""
The end-to-end pipelines, shared by the CLI and the web server.

    index(docs)      -> chunk + embed + store, with dedupe and caching
    summarize(docs)  -> index + summarize (per document when several) + evaluate + export
    ask(question)    -> retrieve + rerank + cited answer

Progress and tokens are reported through callbacks so any front-end can show
them live.
"""
import html
import json
import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

import config
from agents.accuracy_agent import AccuracyAgent
from agents.chunk_agent import ChunkAgent
from agents.embedding_agent import EmbeddingAgent
from agents.ingestion_agent import IngestionAgent
from agents.rag_agent import RAGAgent
from agents.summarization_agent import SummarizationAgent
from core.document import Document
from core.runtime import Runtime
from loaders.file_loader import safe_filename
from rag.vector_store import sha256
from utils.helpers import timed

log = logging.getLogger("pipeline")

Status = Callable[[str, str], None]  # (stage, message)
Token = Callable[[str], None]


@dataclass
class IndexResult:
    chunks: List[str]
    vectors: np.ndarray
    documents: List[Dict] = field(default_factory=list)  # per document: source, chunks, cached


@dataclass
class SummaryResult:
    text: str
    metrics: Dict
    timings: Dict
    path: Optional[Path]  # Markdown export; .json / .html siblings exist too
    documents: List[Dict] = field(default_factory=list)  # [{source, summary}] when several inputs
    cached: bool = False


def _noop(*_):
    pass


class Pipeline:
    def __init__(self, runtime: Runtime = None):
        self.runtime = runtime or Runtime()
        self.ingestion = IngestionAgent(self.runtime)
        self.chunker = ChunkAgent()
        self.embedding = EmbeddingAgent(self.runtime)
        self.summarizer = SummarizationAgent(self.runtime)
        self.rag = RAGAgent(self.runtime, self.summarizer)
        self.accuracy = AccuracyAgent(self.runtime)
        self._checked_store = False

    def _store_ready(self):
        if not self._checked_store:
            self.embedding.reembed_missing()
            self._checked_store = True

    # ------------------------------------------------------------------
    def index(self, docs: List[Document], status: Status = _noop) -> IndexResult:
        self._store_ready()
        all_chunks, all_vectors, per_doc = [], [], []
        for doc in docs:
            if not doc.text.strip():
                continue
            chunks, metadatas = self.chunker.chunk_document(doc)
            if not chunks:
                continue
            doc_meta = self._doc_meta(doc)
            res = self.embedding.index_document(doc.source, doc.text, chunks, metadatas, doc_meta)
            if res.already_indexed and doc_meta.get("original") and not self.runtime.store.document_meta(doc.source).get("original"):
                self.runtime.store.set_document_meta(res.doc_id, doc_meta)  # older index: attach the original file
            state = ("already indexed — reused stored embeddings" if res.already_indexed
                     else f"embedded {res.newly_embedded} new chunk(s)")
            status("indexing", f"{doc.source}: {len(chunks)} chunks, {state}")
            all_chunks.extend(chunks)
            all_vectors.append(res.vectors)
            per_doc.append({"source": doc.source, "chunks": len(chunks), "cached": res.already_indexed,
                            "words": doc.word_count})
        vectors = np.vstack(all_vectors) if all_vectors else np.zeros((0, self.runtime.store.dim), dtype=np.float32)
        return IndexResult(all_chunks, vectors, per_doc)

    def _doc_meta(self, doc: Document) -> Dict:
        """Document metadata for the store; keeps a copy of the original file so pages can be rendered later."""
        meta = {"kind": doc.kind, "page_unit": doc.page_unit, **{k: v for k, v in doc.meta.items() if k != "path"}}
        path = doc.meta.get("path")
        if path and config.KEEP_ORIGINALS and Path(path).suffix.lower() == ".pdf":
            try:
                originals = config.DATA_DIR / "originals"
                originals.mkdir(parents=True, exist_ok=True)
                dest = originals / f"{sha256(doc.text)[:16]}{Path(path).suffix.lower()}"
                if not dest.exists():
                    shutil.copyfile(path, dest)
                meta["original"] = str(dest)
            except OSError as e:
                log.debug("could not keep original: %s", e)
        return meta

    # ------------------------------------------------------------------
    def summarize(self, docs: List[Document], status: Status = _noop, on_token: Token = None) -> SummaryResult:
        docs = [d for d in docs if d.text.strip()]
        if not docs:
            raise ValueError("No text could be extracted from the input.")
        timings: Dict = {}
        with timed(timings, "index_s"):
            indexed = self.index(docs, status)

        status("loading", "Loading language model...")
        with timed(timings, "load_llm_s"):
            llm = self.runtime.llm
        store = self.runtime.store
        key = llm.description
        per_doc: List[Dict] = []

        with timed(timings, "summarize_s"):
            if len(docs) == 1:
                doc = docs[0]
                content_hash = sha256(doc.text)
                cached = store.get_summary(content_hash, key)
                if cached:
                    status("summarizing", "Using cached summary (same document and model).")
                    summary = cached
                else:
                    status("summarizing", f"Summarizing {doc.word_count:,} words with {llm.description}")
                    summary = self.summarizer.summarize_text(doc.text, indexed.chunks, indexed.vectors, on_token=on_token)
                    if summary:
                        store.set_summary(content_hash, key, summary)
                was_cached = bool(cached)
            else:
                # Per-document summaries (each cached individually), then one combined overview.
                for i, doc in enumerate(docs, 1):
                    content_hash = sha256(doc.text)
                    part = store.get_summary(content_hash, key)
                    if not part:
                        status("summarizing", f"[{i}/{len(docs)}] {doc.source} ({doc.word_count:,} words)")
                        chunks, _ = self.chunker.chunk_document(doc)
                        part = self.summarizer.summarize_text(doc.text, chunks, None)
                        if part:
                            store.set_summary(content_hash, key, part)
                    per_doc.append({"source": doc.source, "summary": part})
                status("summarizing", "Combining document summaries...")
                combined = "\n\n".join(f"## {d['source']}\n{d['summary']}" for d in per_doc)
                summary = self.summarizer.combine_summaries(combined, on_token=on_token)
                was_cached = False

        stats = self.runtime.stats
        stats.bump("summaries")
        if was_cached:
            stats.bump("cache_hits")
        status("evaluating", "Scoring summary...")
        raw_text = "\n\n".join(d.text for d in docs)
        metrics = self.accuracy.evaluate(summary, raw_text, indexed.vectors)
        path = self.export(docs, summary, metrics, per_doc) if summary else None
        status("done", "Done.")
        return SummaryResult(summary, metrics, timings, path, per_doc, was_cached)

    # ------------------------------------------------------------------
    def export(self, docs: List[Document], summary: str, metrics: Dict, per_doc: List[Dict]) -> Path:
        """Write Markdown, JSON and HTML versions of the summary. Returns the Markdown path."""
        out_dir = config.DATA_DIR / "summaries"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = safe_filename(Path(docs[0].source).stem)[:60]
        if len(docs) > 1:
            stem += f"_and_{len(docs) - 1}_more"
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = out_dir / f"{stem}_{stamp}"

        sources_md = "\n".join(f"- {d.source}" for d in docs)
        parts = [f"# Summary\n\nSources:\n{sources_md}\n\n{summary}\n"]
        if per_doc:
            parts.append("\n\n---\n\n# Per-document summaries\n")
            parts += [f"\n## {d['source']}\n\n{d['summary']}\n" for d in per_doc]
        markdown = "".join(parts)
        base.with_suffix(".md").write_text(markdown, encoding="utf-8")

        record = {
            "created_at": time.time(),
            "sources": [{"source": d.source, "kind": d.kind, "words": d.word_count, **d.meta} for d in docs],
            "summary": summary,
            "documents": per_doc,
            "metrics": metrics,
            "model": self.runtime.llm.description if self.runtime.is_loaded("llm") else None,
        }
        base.with_suffix(".json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        base.with_suffix(".html").write_text(_html_report(docs, summary, per_doc, metrics), encoding="utf-8")
        return base.with_suffix(".md")

    # ------------------------------------------------------------------
    def ask(self, question: str, history: Optional[List[Tuple[str, str]]] = None, top_k: int = config.TOP_K,
            source: Optional[str] = None, on_token: Token = None, on_sources=None) -> Tuple[str, List[Dict]]:
        self._store_ready()
        self.runtime.stats.bump("questions")
        return self.rag.answer(question, top_k=top_k, history=history, source=source,
                               on_token=on_token, on_sources=on_sources)


def _md_to_html(md: str) -> str:
    """Minimal Markdown -> HTML (headings, bullets, bold) without extra dependencies."""
    out, in_list = [], False
    for line in md.split("\n"):
        s = html.escape(line.rstrip())
        s = s.replace("**", "<b>", 1).replace("**", "</b>", 1) if s.count("**") >= 2 else s
        if s.startswith(("* ", "- ")):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{s[2:]}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if s.startswith("### "):
            out.append(f"<h3>{s[4:]}</h3>")
        elif s.startswith("## "):
            out.append(f"<h2>{s[3:]}</h2>")
        elif s.startswith("# "):
            out.append(f"<h1>{s[2:]}</h1>")
        elif s:
            out.append(f"<p>{s}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def _html_report(docs, summary, per_doc, metrics) -> str:
    sources = "".join(f"<li>{html.escape(d.source)}</li>" for d in docs)
    chips = "".join(f"<span class='chip'>{html.escape(str(k))}: {html.escape(str(v))}</span>" for k, v in metrics.items())
    sections = "".join(f"<details><summary>{html.escape(d['source'])}</summary>{_md_to_html(d['summary'])}</details>"
                       for d in per_doc)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Summary</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:800px;margin:2rem auto;padding:0 1rem;color:#1a1a1a;background:#fff}}
@media(prefers-color-scheme:dark){{body{{color:#e6e6e6;background:#121212}}}}
.chip{{display:inline-block;padding:.1rem .6rem;margin:.2rem;border-radius:1rem;background:rgba(127,127,127,.15);font-size:.85rem}}
details{{margin:.5rem 0;padding:.5rem;border:1px solid rgba(127,127,127,.3);border-radius:.5rem}}</style></head>
<body><h1>Summary</h1><p><b>Sources</b></p><ul>{sources}</ul>{_md_to_html(summary)}
<p>{chips}</p>{"<h2>Per-document summaries</h2>" + sections if sections else ""}</body></html>"""

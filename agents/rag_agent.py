"""
Retrieval-augmented question answering over the persistent store.

Question -> (optional) LLM query rewriting into extra search queries
         -> hybrid search per query, fused -> cross-encoder rerank
         -> neighbouring chunks added when the window allows
         -> numbered context sized to the LLM window -> cited answer.
"""
import logging
import re
from typing import Dict, List, Optional, Tuple

import config
from agents.base_agent import BaseAgent
from agents.summarization_agent import SummarizationAgent

log = logging.getLogger("rag")

_MAX_HISTORY_TURNS = 3
_EXPAND_TOP = 2  # hits that get neighbouring chunks added (keeps the prompt, and answer time, in check)
_REWRITE_PROMPT = (
    "Rewrite the user's question as {n} different short search queries that would find the relevant passages "
    "in a document collection. Use synonyms and more specific terms. Output one query per line, nothing else.\n\n"
    "Question: {q}"
)


def cite_location(hit: Dict) -> str:
    """Human-readable location of a hit: 'report.pdf, p. 12' or 'deck.pptx, slide 3'."""
    md = hit.get("metadata") or {}
    page, end, unit = md.get("page"), md.get("page_end"), md.get("page_unit", "p.")
    if page is None:
        return hit["source"]
    where = f"{unit} {page}" if end in (None, page) else f"{unit} {page}-{end}"
    return f"{hit['source']}, {where}"


class RAGAgent(BaseAgent):
    def __init__(self, runtime, summarizer: SummarizationAgent = None):
        super().__init__("rag", runtime)
        self.summarizer = summarizer or SummarizationAgent(runtime)

    # ------------------------------------------------------------------
    # retrieval
    # ------------------------------------------------------------------
    def rewrite_queries(self, question: str, n: int = 2) -> List[str]:
        """Extra search queries from the LLM (multi-query retrieval). Returns [] on any problem."""
        if not config.MULTI_QUERY or not self.runtime.is_loaded("llm"):
            return []
        try:
            out = self.runtime.llm.generate(_REWRITE_PROMPT.format(n=n, q=question), max_tokens=80,
                                            temperature=0.3, kind="rewrite")
        except Exception as e:
            log.debug("query rewrite failed: %s", e)
            return []
        queries = []
        for line in out.splitlines():
            q = re.sub(r"^[\s\-\*\d\.\)]+", "", line).strip().strip('"')
            if 3 <= len(q) <= 200 and q.lower() != question.lower():
                queries.append(q)
        return queries[:n]

    def retrieve(self, query: str, k: int = config.TOP_K, source: Optional[str] = None,
                 extra_queries: Optional[List[str]] = None) -> List[Dict]:
        store, embedder = self.runtime.store, self.runtime.embedder
        reranker = self.runtime.reranker
        pool = max(k, config.RERANK_POOL) if reranker else k

        fused: Dict[int, Dict] = {}
        for rank_weight, q in [(1.0, query)] + [(0.8, e) for e in (extra_queries or [])]:
            hits = store.search(embedder.embed_query(q), query_text=q, k=pool, hybrid=config.HYBRID_SEARCH, source=source)
            for rank, h in enumerate(hits):
                entry = fused.setdefault(h["id"], dict(h, score=0.0))
                entry["score"] += rank_weight / (60 + rank)  # reciprocal rank fusion across queries
        candidates = sorted(fused.values(), key=lambda h: h["score"], reverse=True)[:pool]

        if reranker and len(candidates) > 1:
            candidates = reranker.rerank(query, candidates, k)
        return candidates[:k]

    # ------------------------------------------------------------------
    # context
    # ------------------------------------------------------------------
    def _expand(self, hit: Dict) -> str:
        """Hit text plus its neighbouring chunks (overlap removed), for fuller context."""
        if not config.CONTEXT_EXPAND or not hit.get("doc_id"):
            return hit["text"]
        try:
            parts = self.runtime.store.neighbors(hit["doc_id"], hit["chunk_index"], radius=1)
        except Exception:
            return hit["text"]
        if len(parts) <= 1:
            return hit["text"]
        text = parts[0]["text"]
        for nxt in parts[1:]:
            text = _merge_overlap(text, nxt["text"])
        return text

    def _build_context(self, hits: List[Dict], token_budget: int) -> Tuple[str, List[Dict]]:
        llm = self.runtime.llm
        parts, used_hits, used = [], [], 0
        for i, h in enumerate(hits):
            body = self._expand(h) if i < _EXPAND_TOP else h["text"]  # neighbours only for the best hits
            block = f"[{len(parts) + 1}] ({cite_location(h)})\n{body}"
            cost = llm.count_tokens(block)
            if used + cost > token_budget:
                block = f"[{len(parts) + 1}] ({cite_location(h)})\n{h['text']}"  # fall back to the bare chunk
                cost = llm.count_tokens(block)
                if used + cost > token_budget and parts:
                    break
            parts.append(block)
            used_hits.append(h)
            used += cost
        return "\n\n".join(parts), used_hits

    # ------------------------------------------------------------------
    # answer
    # ------------------------------------------------------------------
    def answer(self, question: str, top_k: int = config.TOP_K, history: Optional[List[Tuple[str, str]]] = None,
               source: Optional[str] = None, on_token=None, on_sources=None) -> Tuple[str, List[Dict]]:
        """Return (answer, hits used as context). `on_sources` is called with the hits before generation."""
        if self.runtime.store.stats()["chunks"] == 0:
            return "No indexed documents found. Index files first.", []

        llm = self.runtime.llm  # load first: it is the largest model and must get its VRAM
        history = (history or [])[-_MAX_HISTORY_TURNS:]
        # Short follow-ups ("and why?") retrieve better with the previous question attached.
        query = question
        if history and len(question.split()) < 6:
            query = f"{history[-1][0]} {question}"

        hits = self.retrieve(query, k=top_k, source=source, extra_queries=self.rewrite_queries(query))
        if not hits:
            return "No relevant passages found.", []

        history_tokens = sum(llm.count_tokens(q + a) for q, a in history)
        budget = llm.n_ctx - config.ANSWER_MAX_TOKENS - history_tokens - 300
        context, used = self._build_context(hits, max(512, budget))
        if on_sources:
            on_sources(used)
        answer = self.summarizer.answer_question(question, context, history=history, on_token=on_token)
        return answer, used


def _merge_overlap(a: str, b: str, min_overlap: int = 20) -> str:
    """Concatenate b after a, dropping the words b repeats from a's tail (chunk overlap)."""
    aw, bw = a.split(), b.split()
    best = 0
    for n in range(min(len(aw), len(bw), 120), min_overlap - 1, -1):
        if aw[-n:] == bw[:n]:
            best = n
            break
    return a + " " + " ".join(bw[best:])

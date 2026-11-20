"""
Summarization with a local LLM.

* Inputs that fit in the context window are summarized in a single pass.
* Longer inputs use map-reduce: token-budgeted sections are summarized,
  then combined (recursively if needed).
* For very long inputs the number of map calls is capped by first selecting
  the most representative, diverse chunks via their embeddings (MMR).
"""
import logging
from typing import Callable, List, Optional

import numpy as np

import config
from agents.base_agent import BaseAgent
from utils.helpers import chunk_text

log = logging.getLogger("summarizer")

SYSTEM_PROMPT = (
    "You are an expert summarization assistant. Write accurate, well-organised summaries "
    "using only information present in the provided text. Never invent facts."
)
FINAL_PROMPT = (
    "Summarize the following text. Start with a 2-3 sentence overview, then list the key "
    "points as concise bullet points. Keep important names, numbers and conclusions.\n\n"
    "TEXT:\n{text}"
)
MAP_PROMPT = (
    "Summarize this section of a longer document in a few dense bullet points. Keep key facts, "
    "names, numbers and conclusions.\n\nSECTION {i} of {n}:\n{text}"
)
REDUCE_PROMPT = (
    "Below are summaries of consecutive sections of one document. Merge them into a single "
    "coherent summary: a 3-5 sentence overview, then 8-15 bullet points covering the most important "
    "facts, names, numbers and conclusions from across ALL sections. Remove repetition.\n\n"
    "SECTION SUMMARIES:\n{text}"
)
QA_SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the numbered context passages. "
    "Cite passages like [1] or [2][3] after the facts they support. Answer directly and completely. "
    "Only if none of the passages contain relevant information, say that the documents do not cover it."
)

_PROMPT_OVERHEAD = 200  # tokens for system prompt, instructions and chat template


class SummarizationAgent(BaseAgent):
    def __init__(self, runtime):
        super().__init__("summarizer", runtime)

    @property
    def llm(self):
        return self.runtime.llm

    # ------------------------------------------------------------------
    def summarize_text(self, text: str, chunks: Optional[List[str]] = None, vectors: Optional[np.ndarray] = None,
                       max_tokens: int = config.SUMMARY_MAX_TOKENS, on_token: Callable[[str], None] = None) -> str:
        llm = self.llm
        max_tokens = self._clamp(max_tokens)
        budget = llm.n_ctx - max_tokens - _PROMPT_OVERHEAD
        if llm.count_tokens(text) <= budget:
            return self._ask(FINAL_PROMPT.format(text=text), max_tokens, on_token)

        map_tokens = min(320, max_tokens)
        section_budget = llm.n_ctx - map_tokens - _PROMPT_OVERHEAD
        pieces = self._sections(text, chunks, vectors, section_budget)

        partials = []
        for i, piece in enumerate(pieces, 1):
            print(f"\r[summarizer] Section {i}/{len(pieces)}...", end="", flush=True)
            out = self._ask(MAP_PROMPT.format(i=i, n=len(pieces), text=piece), map_tokens)
            if out:
                partials.append(out)
        print()
        return self._reduce(partials, max_tokens, on_token)

    def _sections(self, text, chunks, vectors, budget) -> List[str]:
        llm = self.llm
        max_parts = config.SUMMARY_MAX_PARTS or (24 if self.runtime.hw.has_gpu else 8)

        # Non-overlapping units are cheaper to summarize than overlapping RAG chunks.
        units = chunk_text(text, size=200, overlap=0)
        sizes = [llm.count_tokens(u) for u in units]
        n_sections = -(-sum(sizes) // budget)

        if max_parts > 0 and n_sections > max_parts and chunks and vectors is not None and len(vectors) == len(chunks):
            keep_tokens = budget * max_parts
            units = self._representative(chunks, vectors, keep_tokens)
            sizes = [llm.count_tokens(u) for u in units]
            log.info("Long input: summarizing the %d most representative of %d chunks "
                     "(set SUMMARY_MAX_PARTS=-1 to use everything).", len(units), len(chunks))

        sections, current, used = [], [], 0
        for unit, size in zip(units, sizes):
            if used + size > budget and current:
                sections.append("\n".join(current))
                current, used = [], 0
            current.append(unit)
            used += size
        if current:
            sections.append("\n".join(current))
        return sections

    def _representative(self, chunks: List[str], vectors: np.ndarray, token_budget: int, lam: float = 0.6) -> List[str]:
        """Maximal Marginal Relevance selection: central to the document yet mutually diverse."""
        centroid = vectors.mean(axis=0)
        centroid /= np.linalg.norm(centroid) or 1.0
        relevance = vectors @ centroid
        selected, used = [], 0
        max_sim = np.full(len(chunks), -1.0, dtype=np.float32)
        available = np.ones(len(chunks), dtype=bool)
        while available.any():
            score = lam * relevance - (1 - lam) * np.where(max_sim < 0, 0, max_sim)
            score[~available] = -np.inf
            i = int(np.argmax(score))
            available[i] = False
            cost = self.llm.count_tokens(chunks[i])
            if used + cost > token_budget:
                break
            selected.append(i)
            used += cost
            max_sim = np.maximum(max_sim, vectors @ vectors[i])
        return [chunks[i] for i in sorted(selected)]  # keep document order

    def _clamp(self, max_tokens: int) -> int:
        """Never let the output budget eat the context window (tiny-context models, odd configs)."""
        return max(64, min(max_tokens, self.llm.n_ctx // 3))

    def _reduce(self, partials: List[str], max_tokens: int, on_token) -> str:
        if not partials:
            return ""
        max_tokens = self._clamp(max_tokens)
        if len(partials) == 1:
            if on_token:
                on_token(partials[0])
            return partials[0]
        llm = self.llm
        budget = llm.n_ctx - max_tokens - _PROMPT_OVERHEAD
        joined = "\n\n".join(partials)
        if llm.count_tokens(joined) <= budget:
            return self._ask(REDUCE_PROMPT.format(text=joined), max_tokens, on_token)

        # Too many partial summaries for one prompt: merge in groups, then recurse.
        groups, current, used = [], [], 0
        for p in partials:
            size = llm.count_tokens(p)
            if used + size > budget and current:
                groups.append(current)
                current, used = [], 0
            current.append(p)
            used += size
        groups.append(current)
        if len(groups) >= len(partials):  # cannot merge any further: return what we have
            out = "\n\n".join(partials)
            if on_token:
                on_token(out)
            return out
        merged = [self._ask(REDUCE_PROMPT.format(text="\n\n".join(g)), max_tokens) for g in groups]
        return self._reduce(merged, max_tokens, on_token)

    def _ask(self, prompt: str, max_tokens: int, on_token=None) -> str:
        try:
            return self.llm.generate(prompt, max_tokens=max_tokens, system=SYSTEM_PROMPT, on_token=on_token, kind="summary")
        except KeyboardInterrupt:
            raise
        except Exception as e:
            log.error("Generation failed: %s", e)
            return ""

    def combine_summaries(self, combined: str, max_tokens: int = config.SUMMARY_MAX_TOKENS, on_token=None) -> str:
        """Merge several per-document summaries into one overview (recursively if needed)."""
        prompt = (
            "Below are summaries of several documents. Write one combined overview: 3-5 sentences on what "
            "the documents cover together, then 8-15 bullet points with the most important facts, noting "
            "which document they come from. Remove repetition.\n\nDOCUMENT SUMMARIES:\n{text}"
        )
        llm = self.llm
        max_tokens = self._clamp(max_tokens)
        budget = llm.n_ctx - max_tokens - _PROMPT_OVERHEAD
        if llm.count_tokens(combined) <= budget:
            return self._ask(prompt.format(text=combined), max_tokens, on_token)
        parts = [p for p in combined.split("\n\n## ") if p.strip()]
        return self._reduce(["## " + p if not p.startswith("## ") else p for p in parts], max_tokens, on_token)

    # ------------------------------------------------------------------
    def answer_question(self, question: str, context: str, history: Optional[list] = None,
                        max_tokens: int = config.ANSWER_MAX_TOKENS, on_token=None) -> str:
        messages = [{"role": "system", "content": QA_SYSTEM_PROMPT}]
        for q, a in history or []:
            messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"})
        try:
            return self.llm.chat(messages, max_tokens=max_tokens, temperature=0.1, on_token=on_token, kind="answer")
        except KeyboardInterrupt:
            raise
        except Exception as e:
            log.error("QA failed: %s", e)
            return "QA failed."

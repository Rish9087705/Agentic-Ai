import re
import time
from contextlib import contextmanager
from typing import List, Tuple

_SENTENCE_RE = re.compile(r"(?<=[.!?。])\s+(?=[\"'(\[]?[A-Z0-9])|\n{2,}")
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
_SPACES_RE = re.compile(r"[ \t\f\v ]+")
_MANY_NEWLINES_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalise extracted text: re-join hyphenated line breaks, squeeze whitespace."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = _SPACES_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _MANY_NEWLINES_RE.sub("\n\n", text).strip()


def split_sentences(text: str) -> List[str]:
    parts = _SENTENCE_RE.split(text)
    return [p.strip() for p in parts if p and p.strip()]


def chunk_text_with_offsets(text: str, size: int = 300, overlap: int = 50) -> List[Tuple[str, int]]:
    """
    Split text into chunks of ~`size` words on sentence boundaries, with
    ~`overlap` words repeated between consecutive chunks so facts that span a
    boundary stay retrievable. Returns (chunk, index of its first word in
    `text.split()`), which lets callers map chunks back to pages.
    """
    if not text or not text.strip():
        return []
    size = max(1, size)
    overlap = max(0, min(overlap, size // 2))

    # sentence units (start word index, words); hard-split any "sentence" longer than a chunk
    units: List[Tuple[int, List[str]]] = []
    pos = 0
    for sent in split_sentences(text):
        words = sent.split()
        for i in range(0, len(words), size):
            part = words[i:i + size]
            units.append((pos, part))
            pos += len(part)

    chunks, current, count = [], [], 0
    for unit in units:
        if count + len(unit[1]) > size and current:
            chunks.append((" ".join(w for _, u in current for w in u), current[0][0]))
            # carry trailing sentences forward as overlap
            carry, carried = [], 0
            for u in reversed(current):
                if carried + len(u[1]) > overlap:
                    break
                carry.insert(0, u)
                carried += len(u[1])
            current, count = carry, carried
        current.append(unit)
        count += len(unit[1])
    if current:
        chunks.append((" ".join(w for _, u in current for w in u), current[0][0]))
    return chunks


def chunk_text(text: str, size: int = 300, overlap: int = 50) -> List[str]:
    return [c for c, _ in chunk_text_with_offsets(text, size, overlap)]


@contextmanager
def timed(timings: dict, key: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        timings[key] = round(time.perf_counter() - t0, 2)

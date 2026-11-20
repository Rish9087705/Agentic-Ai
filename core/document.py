"""
A loaded document: its text split into pages (or slides / sheets / chapters),
so chunks can later be traced back to a page number for citations.
"""
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Document:
    source: str
    pages: List[Tuple[Optional[int], str]]  # (page label or None, text)
    kind: str = "file"  # file | youtube | url | audio
    page_unit: str = "p."  # how to cite a page: "p." | "slide" | "sheet" | "chapter"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self._starts: List[int] = []  # cumulative word index at which each page starts
        n = 0
        for _, text in self.pages:
            self._starts.append(n)
            n += len(text.split())
        self.word_count = n

    @classmethod
    def from_text(cls, source: str, text: str, **kw) -> "Document":
        return cls(source, [(None, text)], **kw)

    @property
    def text(self) -> str:
        return "\n\n".join(t for _, t in self.pages if t)

    @property
    def has_pages(self) -> bool:
        return any(label is not None for label, _ in self.pages)

    def page_of_word(self, word_index: int) -> Optional[int]:
        """Page label containing the word at `word_index` of `self.text`."""
        if not self.has_pages or not self.pages:
            return None
        i = max(0, bisect_right(self._starts, word_index) - 1)
        return self.pages[i][0]

    def page_range(self, start_word: int, end_word: int) -> Tuple[Optional[int], Optional[int]]:
        return self.page_of_word(start_word), self.page_of_word(max(start_word, end_word - 1))

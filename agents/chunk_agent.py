from typing import List, Tuple

from agents.base_agent import BaseAgent
from config import CHUNK_OVERLAP, CHUNK_SIZE
from core.document import Document
from utils.helpers import chunk_text, chunk_text_with_offsets


class ChunkAgent(BaseAgent):
    def __init__(self, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
        super().__init__("chunker")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str) -> List[str]:
        return chunk_text(text, size=self.chunk_size, overlap=self.overlap)

    def chunk_document(self, doc: Document) -> Tuple[List[str], List[dict]]:
        """Chunks plus per-chunk metadata (page range) for citations."""
        pieces = chunk_text_with_offsets(doc.text, size=self.chunk_size, overlap=self.overlap)
        chunks, metadatas = [], []
        for i, (chunk, start) in enumerate(pieces):
            md = {"source": doc.source, "chunk_index": i, "kind": doc.kind}
            if doc.has_pages:
                first, last = doc.page_range(start, start + len(chunk.split()))
                md.update(page=first, page_end=last, page_unit=doc.page_unit)
            chunks.append(chunk)
            metadatas.append(md)
        return chunks, metadatas

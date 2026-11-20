"""
Render a page of an original PDF as a PNG with the cited passage highlighted,
for the web UI's page viewer.
"""
import logging
import re
from pathlib import Path
from typing import Optional

log = logging.getLogger("pages")


def render_page(path: str, page: int, query: str = "", dpi: int = 110) -> Optional[bytes]:
    """PNG bytes of `page` (1-based) of the PDF at `path`, or None if it cannot be rendered."""
    p = Path(path)
    if not p.exists() or p.suffix.lower() != ".pdf":
        return None
    try:
        try:
            import pymupdf
        except ImportError:
            import fitz as pymupdf
        with pymupdf.open(p) as doc:
            if page < 1 or page > len(doc):
                return None
            pg = doc[page - 1]
            _highlight(pg, query)
            return pg.get_pixmap(dpi=dpi).tobytes("png")
    except Exception as e:
        log.debug("page render failed: %s", e)
        return None


def _highlight(pg, query: str):
    """Highlight the longest matching phrase of `query`; falls back to shorter windows."""
    words = [w for w in re.findall(r"\w[\w'-]*", query or "") if len(w) > 1]
    if not words:
        return
    for size in (12, 8, 5, 3):
        if size > len(words):
            continue
        for start in range(0, len(words) - size + 1):
            phrase = " ".join(words[start:start + size])
            rects = pg.search_for(phrase)
            if rects:
                for r in rects[:20]:
                    annot = pg.add_highlight_annot(r)
                    annot.update()
                return

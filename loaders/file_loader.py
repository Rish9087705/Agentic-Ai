"""
File loading. Every format is returned as a Document made of pages (PDF
pages, slides, sheets, chapters) so answers can cite where a fact came from.

Scanned PDFs and images are OCR'd with Tesseract when it is installed,
otherwise with RapidOCR (bundled ONNX models, works everywhere).
"""
import csv
import glob
import io
import json
import logging
import os
import re
import shutil
import threading
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import List, Optional, Tuple
from xml.etree import ElementTree

from core.document import Document
from utils.helpers import clean_text

log = logging.getLogger("ingestion")

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".rst", ".log", ".tex", ".py", ".js", ".ts", ".java",
                   ".c", ".cpp", ".h", ".go", ".rs", ".sql", ".yaml", ".yml", ".ini", ".toml", ".xml"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma", ".mp4", ".mkv", ".webm"}
DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".pptx", ".xlsx", ".epub", ".html", ".htm", ".csv", ".json"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | IMAGE_EXTENSIONS | AUDIO_EXTENSIONS | DOCUMENT_EXTENSIONS

Pages = List[Tuple[Optional[int], str]]


def normalize_path(raw: str) -> Path:
    """Accept paths as typed or drag-and-dropped into a terminal (quotes, escapes, ~, file://)."""
    p = raw.strip().strip("'\"")
    if p.startswith("file://"):
        p = p[7:]
    p = p.replace("\\ ", " ")
    return Path(os.path.expandvars(os.path.expanduser(p)))


def expand_inputs(raw_paths: List[str]) -> List[Path]:
    """Resolve files, folders (recursively) and glob patterns into supported files."""
    files: List[Path] = []
    for raw in raw_paths:
        if not raw.strip():
            continue
        p = normalize_path(raw)
        if any(ch in str(p) for ch in "*?[") and not p.exists():
            matches = (Path(m) for m in sorted(glob.glob(str(p), recursive=True)))
            files.extend(m for m in matches if m.is_file() and m.suffix.lower() in SUPPORTED_EXTENSIONS)
        elif p.is_dir():
            files.extend(sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS))
        else:
            files.append(p)
    seen, unique = set(), []
    for f in files:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


class _HTMLText(HTMLParser):
    _SKIP = {"script", "style", "noscript", "head", "nav", "footer"}
    _BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "td", "th"}

    def __init__(self):
        super().__init__()
        self.parts, self._skip, self.title = [], 0, ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> Tuple[str, str]:
    """Return (title, text) for an HTML string."""
    parser = _HTMLText()
    parser.feed(html)
    return parser.title.strip(), "".join(parser.parts)


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------
_rapid_lock = threading.Lock()
_rapid_engine = None


def _rapid_ocr():
    global _rapid_engine
    with _rapid_lock:
        if _rapid_engine is None:
            from rapidocr_onnxruntime import RapidOCR

            _rapid_engine = RapidOCR()
    return _rapid_engine


def ocr_available() -> Optional[str]:
    if shutil.which("tesseract"):
        return "tesseract"
    try:
        import rapidocr_onnxruntime  # noqa: F401

        return "rapidocr"
    except ImportError:
        return None


def _ocr_page(page) -> str:
    """OCR one PyMuPDF page (also used for images opened as documents)."""
    engine = ocr_available()
    if engine == "tesseract":
        try:
            return page.get_textpage_ocr(full=True, dpi=200).extractText()
        except Exception as e:
            log.debug("tesseract failed on page %d: %s", page.number, e)
    if engine:
        try:
            import numpy as np

            pix = page.get_pixmap(dpi=200)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            if pix.n == 4:
                img = img[:, :, :3]
            result, _ = _rapid_ocr()(img)
            return "\n".join(r[1] for r in result or [])
        except Exception as e:
            log.debug("rapidocr failed on page %d: %s", page.number, e)
    return ""


# ---------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------
class FileLoader:
    def load(self, path) -> str:
        return self.load_document(path).text

    def load_document(self, path) -> Document:
        path = normalize_path(str(path))
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        ext = path.suffix.lower()
        if ext in AUDIO_EXTENSIONS:
            raise ValueError("Audio/video files are transcribed by the ingestion agent, not the file loader")
        unit = "p."
        if ext == ".pdf" or ext in IMAGE_EXTENSIONS:
            pages = self._load_pdf(path)
        elif ext == ".docx":
            pages = [(None, self._load_docx(path))]
        elif ext == ".pptx":
            pages, unit = self._load_pptx(path), "slide"
        elif ext == ".xlsx":
            pages, unit = self._load_xlsx(path), "sheet"
        elif ext == ".epub":
            pages, unit = self._load_epub(path), "chapter"
        elif ext in (".html", ".htm"):
            pages = [(None, html_to_text(self._load_txt(path))[1])]
        elif ext == ".csv":
            pages = [(None, self._load_csv(path))]
        elif ext == ".json":
            pages = [(None, self._load_json(path))]
        elif ext in TEXT_EXTENSIONS or self._looks_like_text(path):
            pages = [(None, self._load_txt(path))]
        else:
            raise ValueError(f"Unsupported file type: {ext or path.name}")
        pages = [(label, clean_text(text)) for label, text in pages]
        pages = [(label, text) for label, text in pages if text] or [(None, "")]
        return Document(path.name, pages, page_unit=unit, meta={"path": str(path)})

    # -- formats ----------------------------------------------------------
    def _load_pdf(self, path: Path) -> Pages:
        try:
            try:
                import pymupdf  # PyMuPDF: fastest and most accurate extractor
            except ImportError:
                import fitz as pymupdf  # PyMuPDF < 1.24
        except ImportError:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]

        with pymupdf.open(path) as doc:
            pages = [(page.number + 1, page.get_text("text")) for page in doc]
            scanned = [n for n, t in pages if len(t.strip()) < 20]
            if scanned and len(scanned) >= len(pages) / 2:
                engine = ocr_available()
                if engine:
                    log.info("%s has %d page(s) without text; running OCR with %s...", path.name, len(scanned), engine)
                    todo = set(scanned)
                    pages = [(n, _ocr_page(doc[n - 1]) if n in todo else t) for n, t in pages]
                else:
                    log.warning("%s looks scanned. Install `rapidocr-onnxruntime` or Tesseract to read it.", path.name)
        return pages

    def _load_docx(self, path: Path) -> str:
        from docx import Document as Docx

        doc = Docx(str(path))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(dict.fromkeys(cells)))  # merged cells repeat; dedupe
        return "\n\n".join(parts)

    def _load_pptx(self, path: Path) -> Pages:
        from pptx import Presentation

        pages = []
        for i, slide in enumerate(Presentation(str(path)).slides, 1):
            parts = []
            for shape in slide.shapes:
                if shape.has_text_frame and shape.text_frame.text.strip():
                    parts.append(shape.text_frame.text)
                if getattr(shape, "has_table", False) and shape.has_table:
                    for row in shape.table.rows:
                        cells = [c.text.strip() for c in row.cells if c.text.strip()]
                        if cells:
                            parts.append(" | ".join(cells))
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
                parts.append("Notes: " + slide.notes_slide.notes_text_frame.text)
            pages.append((i, "\n".join(parts)))
        return pages

    def _load_xlsx(self, path: Path) -> Pages:
        from openpyxl import load_workbook

        wb = load_workbook(str(path), read_only=True, data_only=True)
        pages = []
        for i, ws in enumerate(wb.worksheets, 1):
            lines = [f"Sheet: {ws.title}"]
            for row in ws.iter_rows(values_only=True):
                cells = ["" if v is None else str(v) for v in row]
                if any(cells):
                    lines.append(", ".join(cells).rstrip(", "))
            pages.append((i, "\n".join(lines)))
        return pages

    def _load_epub(self, path: Path) -> Pages:
        ns = {"c": "urn:oasis:names:tc:opendocument:xmlns:container", "o": "http://www.idpf.org/2007/opf"}
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            try:
                container = ElementTree.fromstring(z.read("META-INF/container.xml"))
                opf_path = container.find(".//c:rootfile", ns).get("full-path")
                opf = ElementTree.fromstring(z.read(opf_path))
                base = os.path.dirname(opf_path)
                items = {it.get("id"): it.get("href") for it in opf.findall(".//o:manifest/o:item", ns)}
                order = [items[ref.get("idref")] for ref in opf.findall(".//o:spine/o:itemref", ns)
                         if ref.get("idref") in items]
                docs = [os.path.normpath(os.path.join(base, h)) if base else h for h in order]
            except Exception:
                docs = sorted(n for n in names if n.lower().endswith((".xhtml", ".html", ".htm")))
            pages = []
            for i, name in enumerate(docs, 1):
                if name not in names:
                    continue
                pages.append((i, html_to_text(z.read(name).decode("utf-8", errors="replace"))[1]))
        return pages

    def _load_csv(self, path: Path) -> str:
        rows = csv.reader(io.StringIO(self._load_txt(path)))
        return "\n".join(", ".join(r) for r in rows)

    def _load_json(self, path: Path) -> str:
        try:
            return json.dumps(json.loads(self._load_txt(path)), indent=1, ensure_ascii=False)
        except json.JSONDecodeError:
            return self._load_txt(path)

    def _load_txt(self, path: Path) -> str:
        raw = path.read_bytes()
        if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
            return raw.decode("utf-16", errors="replace")
        try:
            return raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            return raw.decode("cp1252", errors="replace")

    @staticmethod
    def _looks_like_text(path: Path) -> bool:
        with open(path, "rb") as f:
            head = f.read(4096)
        return b"\x00" not in head


def safe_filename(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name).strip("_")[:120] or "document"

import json
import zipfile

import config
from agents.chunk_agent import ChunkAgent
from agents.rag_agent import RAGAgent, cite_location
from core.document import Document
from core.pipeline import Pipeline
from evaluation.evaluate import run_eval
from loaders.file_loader import FileLoader
from utils.helpers import chunk_text_with_offsets


def _page(n, sentences=40):
    return " ".join(f"Page {n} sentence {i} says something." for i in range(sentences))


def test_document_pages_and_offsets():
    doc = Document("book.pdf", [(1, _page(1)), (2, _page(2)), (3, _page(3))])
    per_page = len(_page(1).split())
    assert doc.has_pages and doc.word_count == 3 * per_page
    assert doc.page_of_word(0) == 1 and doc.page_of_word(per_page) == 2 and doc.page_of_word(3 * per_page - 1) == 3
    pieces = chunk_text_with_offsets(doc.text, size=150, overlap=0)
    words = doc.text.split()
    for chunk, start in pieces:
        assert words[start:start + 3] == chunk.split()[:3]


def test_chunk_metadata_carries_pages():
    doc = Document("deck.pptx", [(1, _page(1)), (2, _page(2))], page_unit="slide")
    chunks, metas = ChunkAgent(chunk_size=150, overlap=0).chunk_document(doc)
    assert len(chunks) == len(metas) >= 2
    assert metas[0]["page"] == 1 and metas[-1]["page_end"] == 2 and metas[0]["page_unit"] == "slide"
    assert cite_location({"source": "deck.pptx", "metadata": metas[0]}) == "deck.pptx, slide 1"
    assert cite_location({"source": "x.txt", "metadata": {}}) == "x.txt"


def test_pptx_xlsx_epub_loaders(tmp_path):
    from openpyxl import Workbook
    from pptx import Presentation

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Quarterly results"
    slide.placeholders[1].text = "Revenue grew 12 percent"
    prs.save(tmp_path / "deck.pptx")
    doc = FileLoader().load_document(tmp_path / "deck.pptx")
    assert doc.page_unit == "slide" and "Revenue grew 12 percent" in doc.text and doc.pages[0][0] == 1

    wb = Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["region", "amount"])
    ws.append(["north", 42])
    wb.save(tmp_path / "book.xlsx")
    doc = FileLoader().load_document(tmp_path / "book.xlsx")
    assert doc.page_unit == "sheet" and "north, 42" in doc.text and "Sheet: Sales" in doc.text

    with zipfile.ZipFile(tmp_path / "book.epub", "w") as z:
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>')
        z.writestr("OEBPS/content.opf", '<package xmlns="http://www.idpf.org/2007/opf"><manifest>'
                   '<item id="c2" href="ch2.xhtml"/><item id="c1" href="ch1.xhtml"/></manifest>'
                   '<spine><itemref idref="c1"/><itemref idref="c2"/></spine></package>')
        z.writestr("OEBPS/ch1.xhtml", "<html><body><p>Chapter one text.</p></body></html>")
        z.writestr("OEBPS/ch2.xhtml", "<html><body><p>Chapter two text.</p></body></html>")
    doc = FileLoader().load_document(tmp_path / "book.epub")
    assert doc.page_unit == "chapter" and [p[0] for p in doc.pages] == [1, 2]
    assert doc.pages[0][1] == "Chapter one text."


def test_pipeline_single_and_multi(runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BASE_DIR", tmp_path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    pipe = Pipeline(runtime)
    a = Document.from_text("a.txt", "Cats are small furry animals that purr. " * 30)
    b = Document.from_text("b.txt", "The stock market fell sharply on Monday. " * 30)

    res = pipe.summarize([a])
    assert res.text.startswith("summary-") and not res.cached
    assert res.path.exists() and res.path.with_suffix(".json").exists() and res.path.with_suffix(".html").exists()
    assert json.loads(res.path.with_suffix(".json").read_text())["sources"][0]["source"] == "a.txt"
    again = pipe.summarize([a])
    assert again.cached and again.text == res.text

    multi = pipe.summarize([a, b])
    assert len(multi.documents) == 2 and all(d["summary"] for d in multi.documents)
    assert "Per-document summaries" in multi.path.read_text()
    assert runtime.store.stats()["documents"] == 2


def test_rag_with_fake_reranker(runtime):
    class Reverse:
        model_name, device = "fake-reranker", "cpu"

        def rerank(self, query, hits, top_k):
            for i, h in enumerate(hits):
                h["rerank_score"] = float(i)
            return sorted(hits, key=lambda h: -h["rerank_score"])[:top_k]

    runtime.reranker = Reverse()
    pipe = Pipeline(runtime)
    pipe.index([Document.from_text("facts.txt", " ".join(f"Fact number {i}: the invoice total was {i} dollars." for i in range(400)))])
    answer, hits = RAGAgent(runtime).answer("invoice total", top_k=2)
    assert hits and all("rerank_score" in h for h in hits)
    assert hits[0]["rerank_score"] >= hits[-1]["rerank_score"]


def test_eval_runner(runtime):
    pipe = Pipeline(runtime)
    pipe.index([Document.from_text("facts.txt", "FCNR stands for Foreign Currency Non-Resident. Joint accounts allow four persons.")])
    qs = {"source": "facts.txt", "questions": [
        {"q": "What does FCNR stand for?", "expect": ["foreign currency"]},
        {"q": "How many persons on a joint account?", "expect": ["four"]},
        {"q": "What is the capital of France?", "expect": ["paris"]},
    ]}
    report = run_eval(pipe, qs, with_answers=False)
    assert report["summary"]["retrieval_hit_rate"] == round(2 / 3, 3)
    report = run_eval(pipe, qs, with_answers=True)
    assert "answer_accuracy" in report["summary"] and len(report["rows"]) == 3

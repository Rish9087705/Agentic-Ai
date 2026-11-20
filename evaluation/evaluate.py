"""
Tiny regression eval for retrieval and answers.

A question set (tests/eval/*.json) lists questions with keywords a correct
answer must contain. Two scores are reported:

  retrieval hit rate  - fraction of questions whose expected keywords all
                        appear in the retrieved context (no LLM involved,
                        fast; measures chunking + search + reranking)
  answer accuracy     - fraction whose generated answer contains them
"""
import json
import time
from pathlib import Path
from typing import Dict, List

import config


def load_question_set(path: Path = None) -> Dict:
    path = path or config.BASE_DIR / "tests" / "eval" / "testfile_qa.json"
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _contains_all(text: str, expect: List[str]) -> bool:
    low = text.lower()
    return all(e.lower() in low for e in expect)


def run_eval(pipeline, question_set: Dict, with_answers: bool = True, top_k: int = config.TOP_K) -> Dict:
    rows = []
    source = question_set.get("source")
    for item in question_set["questions"]:
        q, expect = item["q"], item["expect"]
        t0 = time.perf_counter()
        hits = pipeline.rag.retrieve(q, k=top_k, source=source)
        context = "\n".join(h["text"] for h in hits)
        row = {"question": q, "retrieved": _contains_all(context, expect), "retrieve_s": round(time.perf_counter() - t0, 2)}
        if with_answers:
            t0 = time.perf_counter()
            answer, _ = pipeline.ask(q, top_k=top_k, source=source)
            row.update(answered=_contains_all(answer, expect), answer_s=round(time.perf_counter() - t0, 2),
                       answer=answer[:160].replace("\n", " "))
        rows.append(row)
    n = len(rows) or 1
    summary = {"questions": len(rows), "retrieval_hit_rate": round(sum(r["retrieved"] for r in rows) / n, 3)}
    if with_answers:
        summary["answer_accuracy"] = round(sum(r["answered"] for r in rows) / n, 3)
        summary["avg_answer_s"] = round(sum(r["answer_s"] for r in rows) / n, 2)
    return {"summary": summary, "rows": rows}


def print_report(report: Dict):
    for r in report["rows"]:
        marks = ("R" if r["retrieved"] else "-") + (("A" if r.get("answered") else "-") if "answered" in r else "")
        print(f"  [{marks:2}] {r['question']}")
        if "answer" in r and not r.get("answered"):
            print(f"        -> {r['answer']}")
    print()
    for k, v in report["summary"].items():
        print(f"{k}: {v}")

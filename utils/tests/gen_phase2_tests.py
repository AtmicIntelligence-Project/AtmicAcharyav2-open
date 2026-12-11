"""
gen_phase2_tests.py — retrieval tests for R9, R10, R4 and R12 (eval_retrieval_prod.py runs them).

  R10 current Ashram   one question per Sri Ramanasramam-today topic (RAG_ashram_today header). Gold: that topic's
                       chunk among the final chunks.
  R9  then vs today    the same today questions must bring no Bhagavan's-time Ashram chunk (RAG_ashram_points), and
                       one question per Bhagavan's-time topic (RAG_ashram_points header) no Ashram-today chunk.
  R4  factual          Sunita's reviewed runs of deep_factual.xlsx and EVALUATION_QUESTIONS2.docx: each factual
  R12 life events      question she approved and did not flag irrelevant, with the Layer-2 chunks that answer used as
                       gold (a pass = one of them among the final chunks). Life, key-date and mother questions are R12.
Questions she rejected or flagged irrelevant have no trusted gold: they go to backend/batch/phase2_needs_gold.xlsx with
her comment, to be given gold by hand.

Output: backend/batch/phase2_tests.jsonl
Usage (repo root): python utils/tests/gen_phase2_tests.py
"""
from __future__ import annotations

import ast
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = os.path.join(ROOT, "backend")
REVIEWS = ((os.path.join(ROOT, "batch", "Statistical_testing_25thOct_2026", "batch_out_sunita (2).jsonl"), "deep_factual"),
           (os.path.join(ROOT, "batch", "batch_out_sunita.jsonl"), "evaluation2"))
LIFE = {"Ramana Maharshi: life", "Key dates", "His mother, Alagammal"}


def ashram() -> list[dict]:
    topics = collections.defaultdict(list)
    for f in ("layer2_biased.jsonl", "layer2_blind.jsonl"):
        for l in open(os.path.join(B, "data", f), encoding="utf-8"):
            r = json.loads(l)
            for col, prefix in (("RAG_ashram_today", "Sri Ramanasramam today "), ("RAG_ashram_points", "Sri Ramanasramam ")):
                if r["id"].startswith(col):
                    topics[(col, r.get("bm25_index", "").removeprefix(prefix))].append(r["id"])
    out = []
    for (col, topic), ids in topics.items():
        if col == "RAG_ashram_today":
            q = f"As a visitor today, what should I know about {topic} at Sri Ramanasramam?"
            out.append({"req": "R10", "turns": [q], "gold": {"type": "chunks", "ids": ids}})
            out.append({"req": "R9", "turns": [q], "gold": {"type": "era", "era": "today", "topic": topic}})
        else:
            q = f"In Bhagavan's time, what was his way at the Ashram regarding: {topic}?"
            out.append({"req": "R9", "turns": [q], "gold": {"type": "era", "era": "then", "topic": topic}})
    return out


def parse(v):
    """Review exports hold some fields as Python reprs ("{'#': '1'}"), others already parsed."""
    return ast.literal_eval(v) if isinstance(v, str) and v[:1] in "[{" else v


def reviewed() -> tuple[list[dict], list[list]]:
    for k, v in (("JWT_SECRET", "unused"), ("HF_API_URL", "http://unused.invalid"), ("HF_API_TOKEN", "unused")):
        os.environ.setdefault(k, v)
    sys.path.insert(0, B)
    from postprocess import is_factual
    out, todo = [], []
    for path, src in REVIEWS:
        for r in map(json.loads, open(path, encoding="utf-8")):
            q, section = r["question"].strip(), r.get("section", "")
            fields = parse(r.get("source_fields")) or {}
            qtype = fields.get("Question Type", "")
            ok = r.get("review_decision") == "approved" and str(r.get("irrelevant")) != "True"
            if not ok:
                todo.append([src, section, q, r.get("review_decision") or "", str(r.get("irrelevant")), r.get("reviewer_comment") or ""])
                continue
            req = "R12" if section in LIFE else "R4" if (qtype in ("Factual", "Date", "Multi-hop") or is_factual(q)) else None
            if req is None:
                continue   # an approved teaching question: not a factual requirement
            chunks = parse(r["layer2_chunks"]) or []
            ids = list(dict.fromkeys(c["chunk_id"].split("#")[0] for c in chunks))
            out.append({"req": req, "turns": [q], "gold": {"type": "chunks", "ids": ids},
                        "source": src, "section": section, "authors": ["reviewed by Sunita"]})
    return out, todo


def main() -> None:
    tests = ashram()
    rev, todo = reviewed()
    seen = set()
    for t in rev:   # the same question in both files once
        if t["turns"][0].lower() not in seen:
            seen.add(t["turns"][0].lower())
            tests.append(t)
    out = os.path.join(B, "batch", "phase2_tests.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for i, t in enumerate(tests, 1):
            fh.write(json.dumps({"tid": f"P2-{i:04d}", **t}, ensure_ascii=False) + "\n")
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "needs gold"
    ws.append(["source", "section", "question", "review_decision", "irrelevant", "reviewer_comment", "gold chunk ids (to fill)"])
    for row in todo:
        ws.append(row + [""])
    wb.save(os.path.join(B, "batch", "phase2_needs_gold.xlsx"))
    print(f"{len(tests)} tests -> {out}:", dict(collections.Counter(t["req"] for t in tests)),
          f"| {len(todo)} reviewed questions need gold -> backend/batch/phase2_needs_gold.xlsx")


if __name__ == "__main__":
    main()

"""
collate_questions.py — every test question in the repo, in one file, for retrieval testing.

Sources (training data — batch/pairs_*.jsonl, synthetic_queries.jsonl, expert_pass.csv — is left out: a test on
the questions the models learnt from measures memory, not retrieval):
  foundation      batch/foundation_qs.docx (numbered = question, the plain paragraphs under it = guidance)
  evaluation      EVALUATION_QUESTIONS.docx (SEED groups, factual, multi-turn, modern seekers)
  evaluation2     EVALUATION_QUESTIONS2.docx (Arunachala, life, teachings, family, devotees, ...)
  final_web       batch/Statistical_testing_25thOct_2026/final_web.docx
  adversarial     batch/Statistical_testing_25thOct_2026/adverserial.docx
  final_eval      batch/Statistical_testing_25thOct_2026/final_evaluation_dataset--do--not--touch.xlsx
  deep_factual    batch/Statistical_testing_25thOct_2026/deep_factual.xlsx (with its Question Type)
  bay_area gold   backend/batch/bay_area_gold_chunks.jsonl: gold chunks joined to the matching foundation question
  srm_app         server/srm_app.pre-anon.db (the last production DB before the DPDP changes): every visitor
                  conversation, its turns in order, with the visitor's pseudonymous user_id. backend/batch/
                  test_authors.json ({user_id: name}) names the testers (Baskar, Sunita) so their questions can be
                  scored separately; users.email is an HMAC fingerprint, so the mapping is made on the server
                  (pii.email_index needs backend/.env). Only the questions are read: no email, answer or other field.
Conversations keep their turns (multi-turn sections, SEED groups) as batch.py reads them. The same question in
several files is one row listing every source.

Output: backend/batch/test_questions.jsonl and .xlsx
  {"qid", "turns", "sources", "sections", "question_type", "guidance", "gold_chunks", "users", "authors"}
Usage (repo root): python utils/tests/collate_questions.py
"""
from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
S = os.path.join(ROOT, "batch", "Statistical_testing_25thOct_2026")
FILES = (("evaluation", os.path.join(ROOT, "EVALUATION_QUESTIONS.docx")),
         ("evaluation2", os.path.join(ROOT, "EVALUATION_QUESTIONS2.docx")),
         ("final_web", os.path.join(S, "final_web.docx")),
         ("adversarial", os.path.join(S, "adverserial.docx")),
         ("final_eval", os.path.join(S, "final_evaluation_dataset--do--not--touch.xlsx")),
         ("deep_factual", os.path.join(S, "deep_factual.xlsx")))
OUT = os.path.join(ROOT, "backend", "batch", "test_questions")
APP_DB = os.path.join(ROOT, "server", "srm_app.pre-anon.db")
AUTHORS = os.path.join(ROOT, "backend", "batch", "test_authors.json")


def app_conversations() -> list[dict]:
    """[{turns, user}] per session from the production DB, read-only."""
    import sqlite3
    con = sqlite3.connect(f"file:{APP_DB}?mode=ro&immutable=1", uri=True)
    by: dict = {}
    for sid, uid, turn, q in con.execute("SELECT session_id, user_id, turn, query FROM conversations ORDER BY timestamp, turn"):
        c = by.setdefault(sid, {"turns": {}, "user": uid})
        c["turns"].setdefault(turn, q)   # a re-asked turn keeps its first wording
    return [{"turns": [c["turns"][t] for t in sorted(c["turns"])], "user": c["user"]} for c in by.values()]


def key(turns: list[str]) -> str:
    return " | ".join(" ".join(re.findall(r"[a-z0-9]+", t.lower())) for t in turns)


def foundation() -> list[dict]:
    """Numbered paragraphs are the questions ("2. He was just ..."), the plain ones under each its guidance."""
    import batch
    out = []
    for _style, text, numbered in batch.docx_paragraphs(os.path.join(ROOT, "batch", "foundation_qs.docx"))[1:]:
        if numbered:
            out.append({"turns": [re.sub(r"^\d+\.\s*", "", text).strip()], "section": "Misconceptions about Bhagavan",
                        "guidance": []})
        elif out:
            out[-1]["guidance"].append(text)
    return out


def question_types() -> dict:
    import openpyxl
    rows = list(openpyxl.load_workbook(os.path.join(S, "deep_factual.xlsx"), read_only=True)["Questions"].iter_rows(values_only=True))
    return {key([str(r[2]).strip()]): r[3] for r in rows[1:] if r[2]}


def main() -> None:
    import batch
    rows: dict = {}

    def add(src: str, turns: list[str], section: str, **extra) -> None:
        turns = [t.strip() for t in turns if t and t.strip()]
        if not turns:
            return
        r = rows.setdefault(key(turns), {"turns": turns, "sources": [], "sections": [], "question_type": "",
                                         "guidance": [], "gold_chunks": [], "users": [], "authors": []})
        r["sources"] += [src] if src not in r["sources"] else []
        r["sections"] += [section] if section and section not in r["sections"] else []
        for k, v in extra.items():
            r[k] = r[k] or v

    for f in foundation():
        add("foundation", f["turns"], f["section"], guidance=f["guidance"])
    for src, path in FILES:
        for c in batch.load_conversations(path):
            add(src, c["turns"], c.get("seed_or_theme") or c.get("section", ""))
    authors = json.load(open(AUTHORS, encoding="utf-8")) if os.path.exists(AUTHORS) else {}
    for c in app_conversations():
        add("srm_app", c["turns"], "")
        r = rows[key([t.strip() for t in c["turns"] if t and t.strip()])] if any(t and t.strip() for t in c["turns"]) else None
        if r is not None:
            r["users"] += [c["user"]] if c["user"] not in r["users"] else []
            name = authors.get(c["user"])
            r["authors"] += [name] if name and name not in r["authors"] else []
    types = question_types()
    for r in rows.values():
        r["question_type"] = types.get(key(r["turns"]), "")
    gold = [json.loads(l) for l in open(os.path.join(ROOT, "backend", "batch", "bay_area_gold_chunks.jsonl"), encoding="utf-8")]
    unmatched = 0
    for g in gold:
        r = rows.get(key([g["question"]]))
        if r is None:   # reworded in the gold set ("This who am I? business" -> "This 'Who am I?' business")
            import difflib
            near = difflib.get_close_matches(key([g["question"]]), [k for k, v in rows.items() if "foundation" in v["sources"]], 1, 0.85)
            r = rows[near[0]] if near else None
        if r is None:
            unmatched += 1
            r = rows.setdefault(key([g["question"]]), {"turns": [g["question"]], "sources": [], "sections": [],
                                                       "question_type": "", "guidance": [], "gold_chunks": [], "users": [], "authors": []})
        r["sources"] += ["bay_area"]
        r["gold_chunks"] = [c["chunk_id"] for c in g["gold_chunks"] if c.get("chunk_id")]

    out = [{"qid": f"Q{i:04d}", **r} for i, r in enumerate(rows.values(), 1)]
    with open(OUT + ".jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "questions"
    ws.append(["qid", "question (turns)", "sources", "authors", "sections", "question_type", "guidance", "gold_chunks"])
    for r in out:
        ws.append([r["qid"], "\n".join(r["turns"]), ", ".join(r["sources"]), ", ".join(r["authors"]), ", ".join(r["sections"]),
                   r["question_type"], "\n".join(r["guidance"]), "\n".join(r["gold_chunks"])])
    wb.save(OUT + ".xlsx")

    import collections
    by = collections.Counter(s for r in out for s in r["sources"])
    print(f"{len(out)} unique questions ({sum(len(r['turns']) > 1 for r in out)} multi-turn) -> {OUT}.jsonl / .xlsx")
    print("per source:", dict(by))
    print("in 2+ sources:", sum(len(r["sources"]) > 1 for r in out), "| with gold chunks:", sum(bool(r["gold_chunks"]) for r in out),
          "| bay_area not matched to foundation:", unmatched)
    app = [r for r in out if "srm_app" in r["sources"]]
    print(f"srm_app: {len(app)} conversations from {len({u for r in app for u in r['users']})} visitors; by author:",
          dict(collections.Counter(a for r in app for a in r["authors"])) or f"none named ({AUTHORS} missing)")


if __name__ == "__main__":
    main()

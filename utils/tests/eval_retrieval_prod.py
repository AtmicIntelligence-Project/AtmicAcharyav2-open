"""
eval_retrieval_prod.py — retrieval tests run the way POST /query runs them: batch.ask -> RAGPipeline.run (query
sanitising, token firewall, turn limits, history, answer cache, retrieve_v2, chunk fitting, prompt), with only the
model call stubbed (no LLM, no HF credits; nothing is generated). Each turn of a test is a turn of one
conversation, with the earlier turns as history. What is judged is what production would show and send:
  final   the Layer-2 chunks retrieve_v2 returned for the prompt (the multi-turn ledger chunk excluded)
  quotes  the Layer-1 quotes displayed (display_flag), and all Layer-1 citations returned
Gold types (one per test, last turn):
  verse    {"title", "work": [keyword], "unit", "n"}  a final chunk labelled "<unit> n" (or a range holding n) of
           that work (same title, or its work keyword); the displayed quote is checked only for naming the work
           (Layer-1 composition quotes carry no verse numbers)
  source   {"pattern"} or {"date"}, {"source"}        a final chunk / quote whose header / reference names it
  keyword  {"keyword"}                                 a final chunk (or displayed quote) carrying that keyword
  chunks   {"ids": [...]}                              a gold chunk among the final chunks
  facts    {"facts": [regex, ...]}                     X
                                                        text: the expected fact reached the model; rank = how many top
                                                        chunks hold them all (utils/tests/r4_r12_facts.jsonl)
  era      {"era": "today" | "then"}                    no final chunk of the other era: Sri Ramanasramam today
                                                        (RAG_ashram_today) vs Bhagavan's time (RAG_ashram_points)
Answers are stubbed, so a multi-turn ledger is built from stub answers, not real ones; the answer cache is the
fresh test DB's (empty) plus data/book_cache.json if built.

Output: <out>.jsonl (one row per test) and a pass-rate summary per requirement.
Usage (repo root): python utils/tests/eval_retrieval_prod.py --tests backend/batch/phase1_tests.jsonl
                   [--out backend/batch/phase1_results] [--limit N] [--no-keyword-first] [--req R6]
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import re
import sys
import tempfile
import time
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = os.path.join(ROOT, "backend")
UNIT = re.compile(r"^(.+?)\s+(verses?|questions?)\s+(\d+)(?:-(\d+))?\b", re.I)   # "Verse 1148" too
STUB = "Sri Bhagavan taught that one should enquire into the source of the I-thought and abide as the Self."


def judge(gold: dict, final: list[dict], quotes: list[dict], cites: list[dict]) -> dict:
    import keywords
    t = gold["type"]
    if t == "verse":
        def is_verse(c):
            m = UNIT.match(c["label"])
            if not m or m.group(2).lower().rstrip("s") != gold["unit"] or not int(m.group(3)) <= gold["n"] <= int(m.group(4) or m.group(3)):
                return False
            return m.group(1) == gold["title"] or bool(set(gold["work"]) & set(c["keywords"]))
        names_work = lambda q: bool(set(gold["work"]) & set(keywords.extract(q["source"] + " " + q["text"]))) or \
            gold["title"].split(" (")[0].lower() in (q["source"] + q["text"]).lower()
        hit = [i for i, c in enumerate(final, 1) if is_verse(c)]
        refs = {f"{w} {gold['unit'][0]}{gold['n']}" for w in gold["work"]}
        exact = lambda q: bool(refs & set(keywords.extract(q["source"] + " " + q["text"])))
        return {"pass": bool(hit), "rank": hit[0] if hit else None, "quote_names_work": any(map(names_work, quotes)),
                "quote_exact_verse": any(map(exact, quotes)), "cite_exact_verse": any(map(exact, cites))}
    if t == "source":
        def match(s: str) -> bool:
            if gold["source"] not in s:
                return False
            return bool(re.search(gold["pattern"], s)) if "pattern" in gold else gold["date"] in keywords.dates(s)
        hit = [i for i, c in enumerate(final, 1) if match(c["header"])]
        return {"pass": bool(hit), "rank": hit[0] if hit else None,
                "quote_hit": any(match(q["source"]) for q in quotes), "cite_hit": any(match(c["source"]) for c in cites)}
    if t == "keyword":
        k = gold["keyword"]
        hit = [i for i, c in enumerate(final, 1) if k in c["keywords"]]
        return {"pass": bool(hit), "rank": hit[0] if hit else None,
                "quote_hit": any(k in keywords.extract(q["text"] + " " + q["source"]) for q in quotes)}
    if t == "era":
        other = "RAG_ashram_points" if gold["era"] == "today" else "RAG_ashram_today"
        wrong = [i for i, c in enumerate(final, 1) if c["id"].startswith(other)]
        return {"pass": not wrong, "rank": None, "wrong_era_ranks": wrong}
    if t == "facts":
        pats = [re.compile(p, re.I) for p in gold["facts"]]
        cover = next((k for k in range(1, len(final) + 1)
                      if all(p.search(" ".join(c["full"] for c in final[:k])) for p in pats)), None)
        return {"pass": cover is not None, "rank": cover,
                "missing": [p.pattern for p in pats if not any(p.search(c["full"]) for c in final)]}
    if t == "chunks":
        hit = [i for i, c in enumerate(final, 1) if c["id"] in gold["ids"]]
        return {"pass": bool(hit), "rank": hit[0] if hit else None}
    raise ValueError(f"unknown gold type {t}")


async def main(a) -> None:
    tests = [json.loads(l) for l in open(a.tests, encoding="utf-8") if l.strip()]
    tests = [t for t in tests if not a.req or t["req"] in a.req][: a.limit or None]
    for k, v in (("JWT_SECRET", "unused"), ("HF_API_URL", "http://unused.invalid"), ("HF_API_TOKEN", "unused")):
        os.environ.setdefault(k, v)   # the model is never called; only a server without backend/.env needs these
    sys.path.insert(0, ROOT)
    import batch
    db_path = os.path.join(tempfile.mkdtemp(), "retrieval_test.db")
    cfg, pipeline_mod, llm, db, token_firewall, reranker, cit, chk = batch.load_backend(db_path)
    cfg.keyword_first = not a.no_keyword_first

    async def generate(prompt):   # the model call, stubbed: retrieval and the prompt run as in production
        return STUB, {}

    pipeline_mod._generate_queued = generate
    seen: dict = {}
    real = pipeline_mod.retriever.retrieve_v2

    def retrieve(*args, **kwargs):
        chunks, citations = real(*args, **kwargs)
        seen["chunks"], seen["citations"] = list(chunks), list(citations)
        return chunks, citations
    pipeline_mod.retriever.retrieve_v2 = retrieve

    pipe, user_id = await batch.start(cfg, db, reranker, cit, chk, pipeline_mod)
    meta = {m["id"]: m for m in chk._meta}
    cfg_note = f"keyword_first={cfg.keyword_first}"
    print(f"{len(tests)} tests | {cfg_note} | test DB {db_path}", flush=True)

    out_rows, t0 = [], time.time()
    with open(a.out + ".jsonl", "w", encoding="utf-8") as fh:
        for i, t in enumerate(tests, 1):
            session_id = str(uuid.uuid4())
            await db.register_session(session_id, user_id, db_path)
            history, result, error = [], None, None
            for turn, q in enumerate(t["turns"], 1):
                seen.clear()
                result, error = await batch.ask(cfg, pipeline_mod, llm, token_firewall, pipe, user_id, session_id, turn, q, history)
                if error:
                    break
                history.append({"question": q, "answer": result.get("explanation") or result.get("answer", "")})
            final = [{"id": c.chunk_id.split("#")[0], "label": meta.get(c.chunk_id.split("#")[0], {}).get("bm25_index", ""),
                      "header": c.header or c.source_label, "keywords": meta.get(c.chunk_id.split("#")[0], {}).get("keywords", []),
                      "rerank": round(c.rerank_score, 3), "text": c.text[:200], "full": f"{c.header} {c.text}"}   # what prompt_builder sends
                     for c in seen.get("chunks", []) if not getattr(c, "is_ledger", False)]
            cites = [{"source": c.source_reference or "", "text": c.text, "display": c.display_flag} for c in seen.get("citations", [])]
            quotes = [c for c in cites if c["display"]]
            verdict = judge(t["gold"], final, quotes, cites) if not error else {"pass": False, "rank": None}
            row = {**t, **verdict, "error": error, "cached": bool((result or {}).get("is_cached")),
                   "final": [{k: v for k, v in c.items() if k != "full"} for c in final], "quotes": [{"source": q["source"], "text": q["text"][:200]} for q in quotes]}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            out_rows.append(row)
            if i % 10 == 0 or i == len(tests):
                el = time.time() - t0
                print(f"{i}/{len(tests)}  {el / i:.1f} s/test  ETA {(len(tests) - i) * el / i / 60:.0f} min", flush=True)
    pending = [x for x in asyncio.all_tasks() if x is not asyncio.current_task()]
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    summary = collections.defaultdict(collections.Counter)
    for r in out_rows:   # per requirement, and per requirement x author (Baskar, Sunita) when tests name one
        for group in [r["req"]] + [f"{r['req']} / {a}" for a in r.get("authors", [])]:
            s = summary[group]
            s["n"] += 1
            s["pass"] += r["pass"]
            s["rank1"] += r["rank"] == 1
            s["quote_hit"] += bool(r.get("quote_hit") or r.get("quote_names_work"))
            s["exact_quote"] += bool(r.get("quote_exact_verse"))
            s["exact_cite"] += bool(r.get("cite_exact_verse"))
            s["errors"] += bool(r["error"])
            s["cached"] += r["cached"]
    lines = [f"# Retrieval test results ({cfg_note})", "", "| Req | Tests | In final | Rank 1 | Displayed quote | Exact verse quoted (among Layer 1 citations) | Errors |",
             "|---|---|---|---|---|---|---|"]
    for req in sorted(summary):
        s = summary[req]
        pct = lambda k: f"{s[k]} ({100 * s[k] / s['n']:.0f}%)"
        exact = f"{s['exact_quote']} ({s['exact_cite']})" if req.startswith("R6") else "-"
        lines.append(f"| {req} | {s['n']} | {pct('pass')} | {pct('rank1')} | {pct('quote_hit')} | {exact} | {s['errors']} |")
    text = "\n".join(lines)
    open(a.out + "_summary.md", "w", encoding="utf-8").write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default=os.path.join(B, "batch", "phase1_tests.jsonl"))
    ap.add_argument("--out", default=os.path.join(B, "batch", "phase1_results"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--req", nargs="*", default=[])
    ap.add_argument("--no-keyword-first", action="store_true")
    args = ap.parse_args()
    args.tests, args.out = os.path.abspath(args.tests), os.path.abspath(args.out)
    asyncio.run(main(args))

"""
eval_gold_retrieval.py — score Layer-2 retrieval against a hand-picked gold set (no LLM, no DB writes).

Each question goes through retriever.retrieve_v2 as a single turn, as POST /query retrieves it. For every
question it reports the 3 final chunks, how many are gold, and whether each gold chunk reached the
candidate pool (anchor-biased + anchor-blind, before the reranker), so a miss reads as a first-stage miss
or a reranking miss.

Gold file: one JSON line per question, {"q_no", "question", "gold_chunks": [{"chunk_id", ...}]}
(backend/batch/bay_area_gold_chunks.jsonl). Web gold chunks (chunk_id null) cannot be retrieved and are
left out of the scores.

Usage (repo root): python utils/tests/eval_gold_retrieval.py [--gold PATH] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BACKEND = os.path.join(ROOT, "backend")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=os.path.join(BACKEND, "batch", "bay_area_gold_chunks.jsonl"))
    ap.add_argument("--out", default=os.path.join(BACKEND, "batch", "bay_area_gold_eval.jsonl"))
    a = ap.parse_args()
    gold_rows = [json.loads(l) for l in open(a.gold, encoding="utf-8")]

    os.chdir(BACKEND)   # config reads backend/.env; data paths are backend-relative
    sys.path.insert(0, BACKEND)
    import chunk_retriever, citation_retriever, reranker, retriever
    reranker.warmup()
    citation_retriever._load_cache()
    chunk_retriever._load_cache()

    base = lambda cid: cid.split("#")[0]   # chunk_fit pieces "id#p1" count as their chunk
    totals = {"q": 0, "any_hit": 0, "gold_in_final": 0, "gold": 0, "gold_in_pool": 0}
    with open(a.out, "w", encoding="utf-8") as out:
        for row in gold_rows:
            gold = [c["chunk_id"] for c in row["gold_chunks"] if c.get("chunk_id")]
            final, _cites = retriever.retrieve_v2(row["question"], [], 1, None)
            final_ids = [base(c.chunk_id) for c in final]
            # the candidate pool the reranker saw (same anchor as retrieve_v2: the Layer-1 anchor quote)
            cites = citation_retriever.retrieve_citations(row["question"])
            anchor = next((c for c in cites if c.is_anchor), None)
            biased, blind, bh = chunk_retriever.retrieve_chunks(row["question"], anchor.v3_vec if anchor else None)
            pool = {h.uid for h in biased + blind} | ({bh.uid} if bh else set())

            hits = [g for g in gold if g in final_ids]
            in_pool = [g for g in gold if g in pool]
            totals["q"] += 1
            totals["any_hit"] += bool(hits)
            totals["gold_in_final"] += len(hits)
            totals["gold"] += len(gold)
            totals["gold_in_pool"] += len(in_pool)
            out.write(json.dumps({
                "q_no": row["q_no"], "question": row["question"], "gold": gold, "final": final_ids,
                "final_rerank": [round(c.rerank_score, 3) for c in final],
                "final_text": [c.text[:300] for c in final], "hits": hits, "gold_in_pool": in_pool,
            }, ensure_ascii=False) + "\n")
            print(f"Q{row['q_no']:>2}  hits {len(hits)}/{min(3, len(gold))}  pool {len(in_pool)}/{len(gold)}  {row['question'][:60]}")

    t = totals
    print(f"\nQuestions with >=1 gold chunk in the final 3: {t['any_hit']}/{t['q']}")
    print(f"Gold chunks in the final 3: {t['gold_in_final']} (of {3 * t['q']} slots)")
    print(f"Gold chunks reaching the candidate pool: {t['gold_in_pool']}/{t['gold']}")
    print(f"Per-question detail: {a.out}")


if __name__ == "__main__":
    main()

"""Build candidate pools for the Llama-1B selector test: per question, 30 layer-1 quotes + 100 layer-2 chunks
(60 anchor-biased + 40 anchor-blind), from the existing retrievers (dense + keyword-first, no reranker).
Queries: Sunita's cases (gold = phrases) + N layer-1 val queries (gold = the quote id).
Usage (repo root):  set -a; . ./.env; set +a; ~/nandi_venv/bin/python utils/scripts/build_selection_pools.py [N=150]
Writes utils/tests/selection_pools.jsonl"""
import json, os, random, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
sys.path.insert(0, f"{ROOT}/utils/tests"); os.chdir(f"{ROOT}/backend"); sys.path.insert(0, ".")
import numpy as np
import chunk_retriever, citation_retriever as cr, expansion, keywords
from config import cfg
from sunita_cases import CASES
cfg.chunk_step2_top_k, cfg.chunk_blind_top_k = 60, 40
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"\s*\|\s*Topics:.*$", "", s)).strip().lower()

cr._load_cache()
l1_by_text = {norm(m["text"]): str(m.get("id", i)) for i, m in enumerate(cr._meta)}
queries = [{"question": q, "phrases": ph, "gold_quote": None} for q, ph in CASES]
val = [json.loads(l) for l in open(f"{ROOT}/NandiReRanker/data/pairs_val.jsonl")]
val = [r for r in val if r["source"] == "layer1_val" and norm(r["positive"]) in l1_by_text]
for r in random.Random(0).sample(val, min(N, len(val))):
    queries.append({"question": r["query"], "phrases": [], "gold_quote": l1_by_text[norm(r["positive"])]})

import embedder, quoter_embedder
bm_l1 = chunk_retriever.build_bm25([m['text'] for m in cr._meta], [''] * len(cr._meta))   # BM25 over the 7,630 quotes
out = open(f"{ROOT}/utils/tests/selection_pools.jsonl", "w")
for n, q in enumerate(queries):
    qq = np.array(quoter_embedder.embed_query(q["question"]), dtype=np.float32)
    qv = np.array(embedder.embed_query(q["question"]), dtype=np.float32)
    blended = cfg.citation_quoter_weight * (cr._quoter_vecs @ qq) + cfg.citation_v2_weight * (cr._v3_vecs @ qv)
    levels = keywords.query_keys(q["question"]) if cfg.keyword_first else []
    kw = [m.get("keywords", ()) for m in cr._meta] if levels else []
    dense = np.argsort(-blended)
    order = list(keywords.matched_first(dense, keywords.pool_keys(levels, kw), kw)[:30])
    order += [int(i) for i in dense if int(i) not in set(map(int, order))][: 30 - len(order)]   # pad: dense order
    biased, blind, _ = chunk_retriever.retrieve_chunks(q["question"])
    if len(biased) + len(blind) < 100:      # keyword filter left a short pool: top up with the unfiltered one
        cfg.keyword_first = False
        b2, k2, _ = chunk_retriever.retrieve_chunks(q["question"])
        cfg.keyword_first = True
        have = {h.uid for h in biased + blind}
        biased += [h for h in b2 if h.uid not in have][: 60 - len(biased)]
        blind += [h for h in k2 if h.uid not in have][: 40 - len(blind)]
    emb = cr._v3_vecs @ qv                                   # Nandi cosine (the challenger's dense half)
    bmq = chunk_retriever.bm25_norm(bm_l1, expansion.expand(q["question"]))
    q["quotes"] = [{"id": str(cr._meta[i].get("id", i)), "text": cr._meta[i]["text"], "qp": float(emb[i]), "bm25": float(bmq[i])} for i in order]
    q["chunks"] = [{"id": h.uid, "text": (h.header + "\n" if h.header else "") + h.text[:1200], "qp": h.qp_sim, "bm25": h.bm25}
                   for h in biased + blind]
    out.write(json.dumps(q) + "\n"); out.flush()
    print(n + 1, len(queries), len(q["quotes"]), len(q["chunks"]), flush=True)

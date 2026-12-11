"""
One-off: embed each data/layer1.jsonl quote with the embedding model (embedder.embed_passages: EmbeddingNandi-450M,
L2-normalised) and write data_cache/citation_v3_vecs.npy (loaded at startup). The text is
citation_retriever.match_text: the dialogue question (if any) + the quote, the same text the
stored AtmicQuoterv3 `embedding` field is computed on.

Usage: python utils/scripts/build_citation_v3_vecs.py
"""
import json
import os

import numpy as np
import sys

B = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "backend")  # scripts live in utils/scripts
sys.path.insert(0, B); os.chdir(B)
import embedder

def match_text(rec: dict) -> str:   # = citation_retriever.match_text (importing it would load the reranker)
    return f"Question: {rec['question']}\n{rec['text']}" if rec.get("question") else rec["text"]


texts = [match_text(json.loads(l)) for l in open(os.path.join(B, "data", "layer1.jsonl"), encoding="utf-8")]
vecs = np.asarray(embedder.embed_passages(texts), dtype=np.float32)
out = os.path.join(B, "data_cache", "citation_v3_vecs.npy")
os.makedirs(os.path.dirname(out), exist_ok=True)
np.save(out, vecs.astype(np.float32))
print(f"wrote {out}: {len(texts)} x {vecs.shape[1]}")

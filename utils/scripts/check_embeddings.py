"""Are the stored vectors in the embedding model's space? Run on the server after copying the data, before starting
the app (the vectors are 1024-dim either way, so a mismatch would not raise: it would just rank badly).

Re-embeds a sample of Layer-2 chunks and Layer-1 quotes with embedder.embed_passages and compares them with what is
stored (layer2_*.jsonl `embedding`, data_cache/citation_v3_vecs.npy): cosine must be >= 0.98. Exit 1 if not.
Usage (repo root, the app's venv): python utils/scripts/check_embeddings.py"""
import json, os, random, sys
import numpy as np

B = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "backend")
sys.path.insert(0, B); os.chdir(B)
import embedder
from config import cfg

random.seed(0)
bad = 0
def check(name, texts, stored):
    global bad
    got = np.asarray(embedder.embed_passages(texts), dtype=np.float32)
    ref = np.asarray(stored, dtype=np.float32)
    cos = (got * ref).sum(1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(ref, axis=1))
    ok = cos.min() >= 0.98
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {len(texts)} sampled, cosine min {cos.min():.4f} mean {cos.mean():.4f}")

print("model:", cfg.embedding_model, "revision:", (cfg.embedding_revision or "none")[:8])
for f in ("layer2_biased.jsonl", "layer2_blind.jsonl"):
    rows = [json.loads(l) for l in open(f"data/{f}", encoding="utf-8")]
    assert len(rows[0]["embedding"]) == cfg.embedding_dim, f"{f}: {len(rows[0]['embedding'])}-dim"
    s = random.sample(rows, 24)
    check(f, [r["text"] for r in s], [r["embedding"] for r in s])
l1 = [json.loads(l) for l in open("data/layer1.jsonl", encoding="utf-8")]
v3 = np.load("data_cache/citation_v3_vecs.npy")
assert v3.shape == (len(l1), cfg.embedding_dim), f"citation_v3_vecs {v3.shape} vs {len(l1)} quotes"
idx = random.sample(range(len(l1)), 24)
mt = lambda r: f"Question: {r['question']}\n{r['text']}" if r.get("question") else r["text"]
check("citation_v3_vecs.npy", [mt(l1[i]) for i in idx], [v3[i] for i in idx])
sys.exit(1 if bad else 0)

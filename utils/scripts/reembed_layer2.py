"""Write the embedding model's vectors into backend/data/layer2_biased.jsonl and layer2_blind.jsonl (`embedding`,
1024-dim, 6 decimals; biased rows first, then blind, the order chunk_retriever loads them).

  python utils/scripts/reembed_layer2.py                     # embeds every chunk's text with embedder.embed_passages
  python utils/scripts/reembed_layer2.py --from-npy FILE     # use vectors already computed (rows in that same order)

The originals are kept as <file>.pre_nandi when absent (first run only). Re-run after any change of the model or
a chunk's text; then run build_citation_v3_vecs.py (Layer 1) and rebuild the graph."""
import argparse, json, os, shutil, sys
import numpy as np

B = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "backend")
FILES = ("layer2_biased.jsonl", "layer2_blind.jsonl")

ap = argparse.ArgumentParser(); ap.add_argument("--from-npy"); a = ap.parse_args()
recs = [[json.loads(l) for l in open(f"{B}/data/{f}", encoding="utf-8")] for f in FILES]
flat = [r for rs in recs for r in rs]
if a.from_npy:
    vecs = np.load(a.from_npy)
else:
    sys.path.insert(0, B); os.chdir(B)
    import embedder
    vecs = np.asarray(embedder.embed_passages([r["text"] for r in flat]), dtype=np.float32)
assert vecs.shape == (len(flat), 1024), f"{vecs.shape} vs {len(flat)} chunks"
assert np.isfinite(vecs).all(), "NaN/inf in the vectors"
vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)   # bf16 weights leave norms within 0.4% of 1
k = 0
for f, rs in zip(FILES, recs):
    p = f"{B}/data/{f}"
    if not os.path.exists(p + ".pre_nandi"): shutil.copy(p, p + ".pre_nandi")
    for r in rs:
        r["embedding"] = [round(float(x), 6) for x in vecs[k]]; k += 1
    with open(p + ".tmp", "w", encoding="utf-8") as out:
        for r in rs: out.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(p + ".tmp", p)
    print(f"{f}: {len(rs)} chunks re-embedded")

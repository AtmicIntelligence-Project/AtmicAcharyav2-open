"""
One-off: add the curated factual summaries (data/factual_summaries.json) to data/layer2_blind.jsonl
as RAG_factual_summaries.jsonl::<id> records, embedded with AtmicEmbeddingv3 ("passage: " prefix,
L2-normalised, 6 decimals; same as the rest of the file). Chunk text = title (+ aliases), a
"Categories:" line and the summary, so both "Who is Suri Nagamma?" and "List the women devotees"
find a chunk written for them. Re-runnable: earlier summary records are replaced, not duplicated.

Usage: python utils/scripts/add_factual_summaries.py
"""
import json
import os

from sentence_transformers import SentenceTransformer

B = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "backend")  # scripts live in utils/scripts
SRC = os.path.join(B, "data", "factual_summaries.json")
PATH = os.path.join(B, "data", "layer2_blind.jsonl")   # facts pool (split_layer2_pools.py)
PREFIX = "RAG_factual_summaries.jsonl::"


def chunk_text(r: dict) -> str:
    head = r["title"] + (f" (also called {', '.join(r['aliases'])})" if r["aliases"] else "")
    return f"{head}\nCategories: {'; '.join(r['categories'])}\n{r['text']}"


def main() -> None:
    records = json.load(open(SRC, encoding="utf-8"))["records"]
    texts = [chunk_text(r) for r in records]
    assert max(map(len, texts)) <= 1200, "summary chunk over chunk_max_chars (1200)"

    model = SentenceTransformer("SriRamanaAtmic/AtmicEmbeddingv3")
    vecs = model.encode(["passage: " + t for t in texts], batch_size=32, normalize_embeddings=True)

    rows = [json.loads(l) for l in open(PATH, encoding="utf-8")]
    rows = [r for r in rows if not r["id"].startswith(PREFIX)]
    for r, text, v in zip(records, texts, vecs):
        rows.append({
            "id": PREFIX + r["id"],
            "text": text,
            "bm25_index": " | ".join(["Factual summary: " + r["title"], *r["aliases"], *r["categories"]]),
            "char_count": len(text),
            "bhagavan": False,   # summaries, not Bhagavan's own words
            "embedding": [round(float(x), 6) for x in v],
        })

    tmp = PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, PATH)
    print(f"wrote {PATH}: {len(records)} summaries, {len(rows)} records")


if __name__ == "__main__":
    main()

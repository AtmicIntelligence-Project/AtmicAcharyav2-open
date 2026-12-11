"""
One-off: copy the Layer-1 fact records (Ashram Fact Sheet + the numbered "Fact N" list) into
data/layer2_blind.jsonl as RAG_facts.jsonl::<layer1 id>, so they reach the model as context and not
only as displayed quotes ("Bhagavan Sri Ramana Maharshi was not married and had no children").
Embedded with AtmicEmbeddingv3 ("passage: " prefix, L2-normalised, 6 decimals; same as the rest of
the file). The header names the source and says who "he" is. Re-runnable: earlier fact records are
replaced, not duplicated.

Usage: python utils/scripts/add_layer1_facts.py
"""
import json
import os
import re

from sentence_transformers import SentenceTransformer

B = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "backend")
SRC = os.path.join(B, "data", "layer1.jsonl")
PATH = os.path.join(B, "data", "layer2_blind.jsonl")
PREFIX = "RAG_facts.jsonl::"


def is_fact(r: dict) -> bool:
    return "Fact Sheet" in r.get("source_reference", "") or bool(re.match(r"Fact \d+", r.get("bm25_index", "")))


def main() -> None:
    facts = [r for r in map(json.loads, open(SRC, encoding="utf-8")) if is_fact(r)]
    model = SentenceTransformer("SriRamanaAtmic/AtmicEmbeddingv3")
    vecs = model.encode(["passage: " + r["text"] for r in facts], batch_size=32, normalize_embeddings=True)

    rows = [r for r in map(json.loads, open(PATH, encoding="utf-8")) if not r["id"].startswith(PREFIX)]
    for r, v in zip(facts, vecs):
        rows.append({
            "id": PREFIX + str(r["id"]),
            "text": r["text"],
            "header": f'{r["source_reference"]} ("he" is Sri Ramana Maharshi)',
            "bm25_index": r.get("bm25_index", ""),
            "char_count": len(r["text"]),
            "bhagavan": False,   # facts about him, not his own words
            "embedding": [round(float(x), 6) for x in v],
        })

    tmp = PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, PATH)
    print(f"wrote {PATH}: {len(facts)} facts, {len(rows)} records")


if __name__ == "__main__":
    main()

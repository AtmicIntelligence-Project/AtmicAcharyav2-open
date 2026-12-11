"""
One-off generator for backend/data_cache/{citation,chunk}_* artifacts.

Reads data/citation/RAG_citation.json and embeds `rag_text` with
AtmicQuoterv1 (70% weight in Step 1's citation score) and `text` with
AtmicEmbeddingv2 (30% weight). Also streams data/RAG_annex.jsonl,
data/RAG_factual.jsonl, data/RAG_gold.jsonl and reuses each record's
already-present `embedding` field (AtmicEmbeddingv2, confirmed — no
re-embedding needed for the chunk pool) to build the Step 2 flat-pool
cache.

The live backend never reads data/ at runtime — this script is run
manually whenever the source data or embedding models change, and its
output is written to backend/data_cache/ (git-ignored), mirroring
build_domain_dictionary.py's convention for backend/domain_dictionary.txt.

Usage:
    python utils/scripts/build_citation_embeddings.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_BACKEND_DIR = os.path.join(_REPO_ROOT, "backend")
sys.path.insert(0, _BACKEND_DIR)  # so `import embedder, quoter_embedder, config` work standalone

from config import cfg  # noqa: E402
import embedder  # noqa: E402
import quoter_embedder  # noqa: E402

_CITATION_PATH = os.path.join(_REPO_ROOT, "data", "citation", "RAG_citation.json")
_JSONL_PATHS = [
    os.path.join(_REPO_ROOT, "data", fname)
    for fname in ("RAG_annex.jsonl", "RAG_factual.jsonl", "RAG_gold.jsonl")
]
_OUT_DIR = os.path.join(_BACKEND_DIR, cfg.citation_cache_dir)


def _l2_normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def build_citations() -> None:
    with open(_CITATION_PATH, encoding="utf-8") as f:
        data = json.load(f)
    records = data["records"]

    rag_texts = [r.get("rag_text", "") for r in records]
    texts = [r.get("text", "") for r in records]

    print(f"Embedding {len(records)} citation records with AtmicQuoterv1 (rag_text)...")
    quoter_vecs = np.array(quoter_embedder.embed_passages(rag_texts), dtype=np.float32)

    print(f"Embedding {len(records)} citation records with AtmicEmbeddingv2 (text)...")
    v2_vecs = np.array(embedder.embed_passages(texts), dtype=np.float32)

    quoter_vecs = _l2_normalise(quoter_vecs)
    v2_vecs = _l2_normalise(v2_vecs)

    os.makedirs(_OUT_DIR, exist_ok=True)
    np.save(os.path.join(_OUT_DIR, cfg.citation_quoter_vecs_file), quoter_vecs)
    np.save(os.path.join(_OUT_DIR, cfg.citation_v2_vecs_file), v2_vecs)

    meta = [
        {
            "id": r.get("id"),
            "text": r.get("text", ""),
            "rag_text": r.get("rag_text", ""),
            "work_title": r.get("work_title", ""),
            "section": r.get("section", ""),
            "verse_label": r.get("verse_label", ""),
            "category": r.get("category", ""),
            "source_reference": r.get("source_reference", ""),
            "thematic_tags": r.get("thematic_tags", []),
        }
        for r in records
    ]
    with open(os.path.join(_OUT_DIR, cfg.citation_meta_file), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    print(f"Citations: {len(records)} records, quoter_vecs {quoter_vecs.shape}, v2_vecs {v2_vecs.shape}")


def build_chunks() -> None:
    meta: list[dict] = []
    vecs: list[list[float]] = []

    for path in _JSONL_PATHS:
        tag = os.path.splitext(os.path.basename(path))[0]  # RAG_annex / RAG_factual / RAG_gold
        n_in_file = 0
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                emb = r.get("embedding")
                span = r.get("span")
                if not emb or not span:
                    continue
                uid = f"{tag}::{r.get('chunk_id') or r.get('id') or i}"
                meta.append({
                    "uid": uid,
                    "span": span,
                    "source_file": r.get("canonical_book") or r.get("source") or tag,
                    "collection_tag": tag,
                })
                vecs.append(emb)
                n_in_file += 1
        print(f"  {tag}: {n_in_file} records")

    vecs_arr = np.array(vecs, dtype=np.float32)
    vecs_arr = _l2_normalise(vecs_arr)

    os.makedirs(_OUT_DIR, exist_ok=True)
    np.save(os.path.join(_OUT_DIR, cfg.chunk_v2_vecs_file), vecs_arr)
    with open(os.path.join(_OUT_DIR, cfg.chunk_meta_file), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    print(f"Chunks: {len(meta)} records from {len(_JSONL_PATHS)} files, vecs {vecs_arr.shape}")


def main() -> None:
    build_citations()
    build_chunks()


if __name__ == "__main__":
    main()

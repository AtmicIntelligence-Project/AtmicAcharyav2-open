"""
Calibration script — computes average cosine similarity scores to help
choose display/filter thresholds for the RAG pipeline.

Two independent calibrations, matching the two scoring stages in the
retrieval pipeline:

1. Citation stage (AtmicQuoterv1, no query/passage prefix — see
   quoter_embedder.py): reads cutoff/cite_cutoff.jsonl (query/pos/neg
   triplets) and reports mean cosine(query, pos) vs mean cosine(query, neg).

2. Chunk/NLI stage (AtmicEmbeddingv2, E5 'query: '/'passage: ' prefixes —
   see embedder.py): reads cutoff/chunk_cutoff.jsonl (query/span/label
   rows) and reports mean cosine(query, span) grouped by label
   (entailment/contradiction/neutral).

Run from the backend/ directory (or anywhere — paths are resolved
relative to the repo root) with no environment/config dependency; it
loads the two SentenceTransformer models directly by name rather than
going through config.py, since both HF repos are public.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parents[2]
CITE_CUTOFF_PATH = REPO_ROOT / "cutoff" / "cite_cutoff.jsonl"
CHUNK_CUTOFF_PATH = REPO_ROOT / "cutoff" / "chunk_cutoff.jsonl"

QUOTER_MODEL_NAME = "SriRamanaAtmic/AtmicQuoterv1"
EMBED_MODEL_NAME = "SriRamanaAtmic/AtmicEmbeddingv2"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def cosine_matrix_diag(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between two equal-length, L2-normalised matrices."""
    return np.sum(a * b, axis=1)


def summarize(name: str, scores: list[float]) -> None:
    if not scores:
        print(f"  {name}: n=0")
        return
    print(
        f"  {name}: n={len(scores)}  mean={mean(scores):.4f}  "
        f"std={pstdev(scores):.4f}  min={min(scores):.4f}  max={max(scores):.4f}"
    )


def calibrate_citations() -> None:
    print(f"\n=== Citation stage ({QUOTER_MODEL_NAME}) — {CITE_CUTOFF_PATH.name} ===")
    rows = load_jsonl(CITE_CUTOFF_PATH)
    model = SentenceTransformer(QUOTER_MODEL_NAME)

    queries = [r["query"] for r in rows]
    query_vecs = model.encode(queries, normalize_embeddings=True, show_progress_bar=True)

    pos_scores: list[float] = []
    neg_scores: list[float] = []

    # Flatten all pos/neg passages once for a single batched encode pass.
    flat_pos_texts, flat_pos_row = [], []
    flat_neg_texts, flat_neg_row = [], []
    for i, r in enumerate(rows):
        for p in r["pos"]:
            flat_pos_texts.append(p)
            flat_pos_row.append(i)
        for n in r["neg"]:
            flat_neg_texts.append(n)
            flat_neg_row.append(i)

    pos_vecs = model.encode(flat_pos_texts, normalize_embeddings=True, show_progress_bar=True)
    neg_vecs = model.encode(flat_neg_texts, normalize_embeddings=True, show_progress_bar=True)

    pos_query_vecs = query_vecs[flat_pos_row]
    neg_query_vecs = query_vecs[flat_neg_row]

    pos_scores = cosine_matrix_diag(pos_query_vecs, pos_vecs).tolist()
    neg_scores = cosine_matrix_diag(neg_query_vecs, neg_vecs).tolist()

    summarize("positives (query vs pos)", pos_scores)
    summarize("negatives (query vs neg)", neg_scores)
    if pos_scores and neg_scores:
        print(f"  separation (mean_pos - mean_neg): {mean(pos_scores) - mean(neg_scores):.4f}")
        midpoint = (mean(pos_scores) + mean(neg_scores)) / 2
        print(f"  suggested midpoint threshold: {midpoint:.4f}")


def calibrate_chunks() -> None:
    print(f"\n=== Chunk/NLI stage ({EMBED_MODEL_NAME}) — {CHUNK_CUTOFF_PATH.name} ===")
    rows = load_jsonl(CHUNK_CUTOFF_PATH)
    model = SentenceTransformer(EMBED_MODEL_NAME)

    # E5 asymmetric prefixes, matching embedder.py's embed_query/embed_passages convention.
    queries = [f"query: {r['query']}" for r in rows]
    spans = [f"passage: {r['span']}" for r in rows]
    labels = [r["label"] for r in rows]

    query_vecs = model.encode(queries, normalize_embeddings=True, show_progress_bar=True)
    span_vecs = model.encode(spans, normalize_embeddings=True, show_progress_bar=True)
    scores = cosine_matrix_diag(query_vecs, span_vecs).tolist()

    by_label: dict[str, list[float]] = {}
    for label, score in zip(labels, scores):
        by_label.setdefault(label, []).append(score)

    for label in ("entailment", "neutral", "contradiction"):
        if label in by_label:
            summarize(label, by_label[label])
    # Any labels outside the expected three, if present.
    for label, s in by_label.items():
        if label not in ("entailment", "neutral", "contradiction"):
            summarize(label, s)


if __name__ == "__main__":
    calibrate_citations()
    calibrate_chunks()

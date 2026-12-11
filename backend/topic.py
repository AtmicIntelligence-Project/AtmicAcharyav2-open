"""
topic.py — classify a query embedding to the nearest topic centroid.

Topics = source file of the Production L2 chunks (id prefix before '::', e.g. 'RAG_bio').
Centroids are built by scripts/build_topic_centroids.py into data/topic_centroids.npz.
Layer-1 chunks have no source-file label and are not used.

Pipeline hook (after the query is embedded):
    import topic
    label = topic.classify(query_embedding)   # None if centroids file is missing
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np

CENTROIDS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "topic_centroids.npz")
_cache: Optional[tuple[list[str], np.ndarray]] = None


def build_centroids(chunks, embed) -> tuple[list[str], np.ndarray]:
    """chunks: iterable of (label, text); embed: list[str] -> list[vector]. Returns (labels, unit-norm centroids)."""
    by: dict[str, list[str]] = {}
    for label, text in chunks:
        by.setdefault(label, []).append(text)
    labels = sorted(by)
    cents = np.stack([np.mean(np.asarray(embed(by[l]), dtype=np.float32), axis=0) for l in labels])
    return labels, cents / np.linalg.norm(cents, axis=1, keepdims=True)


def nearest(vec: Sequence[float], labels: list[str], cents: np.ndarray) -> str:
    v = np.asarray(vec, dtype=np.float32)
    return labels[int(np.argmax(cents @ (v / np.linalg.norm(v))))]


def classify(vec: Sequence[float], path: str = CENTROIDS_PATH) -> Optional[str]:
    global _cache
    if _cache is None:
        if not os.path.exists(path):
            return None
        z = np.load(path, allow_pickle=False)
        _cache = (list(z["labels"]), z["centroids"])
    return nearest(vec, *_cache)

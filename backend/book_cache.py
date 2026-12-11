"""
book_cache.py — pre-approved answers to the book questions (utils/scripts/seed_book_cache.py).

Each entry is a question from the expert Q&A set (AtmicQuoter/expert_pass.csv) whose answer is Bhagavan's
own words in the books. The seeding script put those words to the model as the first context chunk; the
explanation it wrote is the cached answer. An entry matches on its question and its paraphrases.

db.cache_lookup checks this before the cached_conversations table, for a first question only (a
follow-up depends on the conversation): a hit is a cosine >= cfg.cache_cosine_threshold (0.95) between the
query and any phrasing, both embedded with embedder.embed_query. Missing files = no book cache.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Optional, Tuple

import numpy as np

from config import cfg

logger = logging.getLogger(__name__)

_DIR = os.path.dirname(os.path.abspath(__file__))
ENTRIES_PATH = os.path.join(_DIR, "data", "book_cache.json")
VECS_PATH = os.path.join(_DIR, "data_cache", "book_cache_vecs.npy")

_entries: Optional[list] = None
_vecs: Optional[np.ndarray] = None
_row_entry: Optional[np.ndarray] = None   # vector row -> entry index


def _load() -> None:
    global _entries, _vecs, _row_entry
    if _entries is not None:
        return
    if not (os.path.exists(ENTRIES_PATH) and os.path.exists(VECS_PATH)):
        _entries, _vecs, _row_entry = [], np.zeros((0, cfg.embedding_dim), np.float32), np.zeros(0, int)
        return
    data = json.load(open(ENTRIES_PATH, encoding="utf-8"))
    vecs = np.load(VECS_PATH).astype(np.float32)
    rows = np.asarray(data["vec_entry"], dtype=int)
    if len(rows) != len(vecs):
        raise RuntimeError(f"{VECS_PATH} has {len(vecs)} rows but book_cache.json maps {len(rows)}: rebuild with seed_book_cache.py --write-only")
    _entries, _vecs, _row_entry = data["entries"], vecs, rows
    logger.info("Book cache: %d answers, %d phrasings", len(_entries), len(vecs))


def lookup(query_emb) -> Optional[Tuple[str, float]]:
    """(answer, confidence) for the best phrasing at or above the threshold, else None."""
    _load()
    if not len(_vecs):
        return None
    q = np.asarray(query_emb, dtype=np.float32)
    sims = _vecs @ (q / (np.linalg.norm(q) or 1.0))
    best = int(np.argmax(sims))
    if sims[best] < cfg.cache_cosine_threshold:
        return None
    e = _entries[_row_entry[best]]
    logger.info("Book cache hit (cos %.3f): %s", sims[best], e["question"][:80])
    return e["answer"], e["confidence"]

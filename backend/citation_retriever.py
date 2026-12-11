"""
citation_retriever.py — Layer 1: citation ("quote") retrieval.

Corpus: data/layer1.jsonl — only the words of Bhagavan / Muruganar. Passage vectors are the Nandi embedding
(data_cache/citation_v3_vecs.npy, built by utils/scripts/build_citation_v3_vecs.py); the jsonl's stored
`embedding` (AtmicQuoterv3) is no longer used.

Flow:
  1. keyword filter, then RRF(BM25 rank, Nandi embedding rank) -> top cfg.citation_top_k (10)
  2. AtmicReRanker over the 10, + small glossary-overlap bonus for ordering -> top 2 (citation_final_k)
  3. A hit is displayed (display_flag) only if its rerank score clears citation_display_threshold; the best
     reranked hit is the anchor and carries next_step_flag. At most 2 hits are displayed.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

import chunk_retriever
import embedder
import expansion
import glossary
import keywords
import reranker
from config import cfg

logger = logging.getLogger(__name__)

_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_PATH = os.path.join(_BACKEND_DIR, "data", "layer1.jsonl")
_V3_CACHE = os.path.join(_BACKEND_DIR, "data_cache", "citation_v3_vecs.npy")

_MAX_DISPLAY = 2


@dataclass
class CitationHit:
    citation_id: str
    text: str
    source_reference: str
    label: str              # bm25_index keyword label (book/chapter/topic)
    embed_score: float      # RRF of BM25 and embedding ranks (pre-rerank)
    embedding_score: float  # raw Nandi cosine
    rerank_score: float     # AtmicReRanker score in [0, 1]
    rank: int = 0
    is_anchor: bool = False
    display_flag: bool = False
    next_step_flag: bool = False  # the next-step chunk is the anchor C1
    # retrievals-table fields (db.PipelineLogger.log_retrieval reads via getattr)
    layer: int = 1
    corpus: str = "bhagavan"
    collection: str = "layer1"
    origin: str = "layer1"

    @property
    def chunk_id(self) -> str:
        return f"layer1::{self.citation_id}"

    @property
    def rag_text(self) -> str:  # back-compat name for "the passage text"
        return self.text


_meta: Optional[List[dict]] = None
_bm25 = None
_v3_vecs: Optional[np.ndarray] = None


def _load_cache() -> None:
    """Lazily load layer1 records + vectors once."""
    global _meta, _bm25, _v3_vecs
    if _meta is not None:
        return

    with open(_DATA_PATH, encoding="utf-8") as f:
        meta = [{k: v for k, v in json.loads(line).items() if k != "embedding"} for line in f]

    if not os.path.exists(_V3_CACHE):  # passages are never embedded while live
        raise RuntimeError(f"{_V3_CACHE} missing — run utils/scripts/build_citation_v3_vecs.py")
    v3 = np.load(_V3_CACHE)
    if len(v3) != len(meta):
        raise RuntimeError(f"{_V3_CACHE} has {len(v3)} rows but layer1.jsonl has {len(meta)}; delete it to rebuild")

    _bm25 = chunk_retriever.build_bm25([m["text"] for m in meta], [m.get("bm25_index", "") for m in meta], getattr(cfg, "bm25_keyword_boost", 3))
    _meta, _v3_vecs = meta, v3
    logger.info("Layer1 loaded: %d records, v3 %s", len(meta), v3.shape)


def _check_dims(q: np.ndarray, vecs: np.ndarray, name: str) -> None:
    if q.shape[0] != vecs.shape[1]:
        raise RuntimeError(
            f"{name}: model returns {q.shape[0]}-dim vectors but stored layer-1 vectors are "
            f"{vecs.shape[1]}-dim — re-embed layer1 with the deployed model."
        )


def overlap_bonus(query: str, texts: List[str]) -> List[float]:
    """Per-text bonus: cfg.citation_overlap_boost * min(shared glossary terms, 3) / 3."""
    if not cfg.citation_overlap_boost:
        return [0.0] * len(texts)
    q = glossary.terms_in(query, cfg.citation_overlap_min_len)
    return [cfg.citation_overlap_boost * min(len(q & glossary.terms_in(t, cfg.citation_overlap_min_len)), 3) / 3
            for t in texts] if q else [0.0] * len(texts)


def select_hits(fused, emb, rerank, top_idx, meta, final_k, threshold, bonus=None) -> List[CitationHit]:
    """Pure selection step: (rerank + overlap bonus) order -> top final_k; the best is the anchor; a hit is displayed
    when its raw rerank score clears `threshold` (at most _MAX_DISPLAY)."""
    order = np.argsort(-(np.asarray(rerank) + (0 if bonus is None else np.asarray(bonus))))[:final_k]
    hits = []
    for rank, pos in enumerate(order, start=1):
        i = top_idx[pos]
        rec = meta[i]
        hits.append(CitationHit(
            citation_id=str(rec.get("id", i)),
            text=rec.get("text", ""),
            source_reference=rec.get("source_reference", ""),
            label=rec.get("bm25_index", ""),
            embed_score=float(fused.get(int(i), 0.0)),
            embedding_score=float(emb[i]),
            rerank_score=float(rerank[pos]),
            rank=rank,
        ))
    if hits:
        hits[0].is_anchor = hits[0].next_step_flag = True
    for h in hits[:_MAX_DISPLAY]:
        h.display_flag = h.rerank_score > threshold
    return hits


def _candidates(query: str, keyword_query: str):
    """Hybrid search for one query: (fused RRF scores, Nandi cosines, candidate rows best first)."""
    q_v3 = np.array(embedder.embed_query(query), dtype=np.float32)
    _check_dims(q_v3, _v3_vecs, "AtmicEmbeddingv3")
    emb = _v3_vecs @ q_v3
    bm = chunk_retriever.bm25_norm(_bm25, expansion.expand(query))
    levels = keywords.query_keys(keyword_query) if cfg.keyword_first else []   # only quotes naming them are scored
    _kw = [m.get("keywords", ()) for m in _meta] if levels else []
    keys = keywords.pool_keys(levels, _kw)
    by_bm = [int(j) for j in keywords.matched_first(np.argsort(-bm), keys, _kw)[:50] if bm[j] > 0]
    by_emb = [int(j) for j in keywords.matched_first(np.argsort(-emb), keys, _kw)[:50]]
    fused = chunk_retriever._rrf(by_bm, by_emb, k=cfg.rrf_k)
    return fused, emb, sorted(fused, key=fused.get, reverse=True)


def retrieve_citations(query: str, keyword_query: Optional[str] = None) -> List[CitationHit]:
    """Up to cfg.citation_final_k hits in rerank order. Synchronous / CPU-bound. `keyword_query` (default: the
    query) sets the keyword base and the pinned reference; the query ranks. When the gazetteer knows a name in the
    query, cfg.expanded_reserve more candidates come from searching the alias-expanded query, and the cross-encoder
    compares those against the expanded query."""
    _load_cache()
    if not _meta:
        return []
    kq = keyword_query or query
    fused, emb, ranked = _candidates(query, kq)
    top_idx = np.array(ranked[: min(cfg.citation_top_k, len(_meta))], dtype=int)
    texts = [_meta[i]["text"] for i in top_idx]
    rerank = list(reranker.score_pairs(query, texts))
    if eq := expansion.alias_query(query):
        fused_x, emb_x, ranked_x = _candidates(eq, kq)
        extra = [i for i in ranked_x if i not in set(map(int, top_idx))][: cfg.expanded_reserve]
        if extra:
            x_texts = [_meta[i]["text"] for i in extra]
            rerank += reranker.score_pairs(eq, x_texts)
            top_idx, texts = np.array([*top_idx, *extra], dtype=int), texts + x_texts
            fused = {**fused_x, **fused}
            emb = np.maximum(emb, emb_x)
    hits = select_hits(fused, emb, rerank, top_idx, _meta,
                       min(cfg.citation_final_k, len(top_idx)), cfg.citation_display_threshold, overlap_bonus(query, texts))
    if cfg.keyword_first:
        pin_quotes(kq, hits, {str(m.get("id", i)): m.get("keywords", ()) for i, m in ((i, _meta[i]) for i in top_idx)})
    return hits


def pin_quotes(query: str, hits: List[CitationHit], kw_by_id: dict) -> None:
    """An exact reference the question names ("Talk 169", "Day by Day ... 24 November 1945") is a direct pull: the
    quotes carrying it are displayed (best reranked first, up to the display limit, whatever their Quoter score)
    and the best one is the anchor. Other questions: unchanged."""
    mask = keywords.pin_mask(query, [kw_by_id.get(h.citation_id, ()) for h in hits])
    pinned = sorted((h for h, m in zip(hits, mask) if m), key=lambda h: -h.rerank_score)[:_MAX_DISPLAY]
    if not pinned:
        return
    for h in hits:
        h.display_flag = False
        h.is_anchor = h.next_step_flag = False
    for h in pinned:
        h.display_flag = True
    pinned[0].is_anchor = pinned[0].next_step_flag = True

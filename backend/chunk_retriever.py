"""
chunk_retriever.py — Layer 2: context retrieval from
data/layer2_biased.jsonl (anchor-biased) and data/layer2_blind.jsonl
(anchor-blind). Each record carries a stored AtmicEmbeddingv3 vector, a
`bhagavan` flag (retro-scored at build time: chunk contains Bhagavan's own
words) and a `bm25_index` keyword label (book / chapter / verse / topic).

  Each pool (anchor-biased, anchor-blind) is searched on its own: keyword filter, then RRF(BM25 rank,
  Nandi embedding rank), top cfg.chunk_step2_top_k / cfg.chunk_blind_top_k (10 each) -> cross-encoder.
  Bhagavan chunk       = highest query-passage score among ALL Layer-2 chunks
                         flagged bhagavan

BM25 document = chunk text + bm25_index tokens repeated bm25_keyword_boost
times, so queries naming a book / chapter / composition hit that section.
The query is gazetteer-expanded (expansion.py) for BM25 only.
This module never reads anything but backend/data/ at runtime.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

import embedder
import expansion
import keywords
from config import cfg

logger = logging.getLogger(__name__)

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_CORPORA = (("anchor_biased", "layer2_biased.jsonl"), ("anchor_blind", "layer2_blind.jsonl"))


# ── Static English stopword set — no nltk dependency, matches the ────────────
# DOMAIN_KEYWORDS self-contained-static-data style already used in retriever.py.
STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "arent", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "couldnt", "did", "didnt",
    "do", "does", "doesnt", "doing", "dont", "down", "during", "each", "few",
    "for", "from", "further", "had", "hadnt", "has", "hasnt", "have", "havent",
    "having", "he", "hed", "hell", "hes", "her", "here", "heres", "hers",
    "herself", "him", "himself", "his", "how", "hows", "i", "id", "ill", "im",
    "ive", "if", "in", "into", "is", "isnt", "it", "its", "itself", "lets",
    "me", "more", "most", "mustnt", "my", "myself", "no", "nor", "not", "of",
    "off", "on", "once", "only", "or", "other", "ought", "our", "ours",
    "ourselves", "out", "over", "own", "same", "shant", "she", "shed", "shell",
    "shes", "should", "shouldnt", "so", "some", "such", "than", "that", "thats",
    "the", "their", "theirs", "them", "themselves", "then", "there", "theres",
    "these", "they", "theyd", "theyll", "theyre", "theyve", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "wasnt",
    "we", "wed", "well", "were", "weve", "werent", "what", "whats", "when",
    "whens", "where", "wheres", "which", "while", "who", "whos", "whom", "why",
    "whys", "with", "wont", "would", "wouldnt", "you", "youd", "youll", "youre",
    "youve", "your", "yours", "yourself", "yourselves", "also", "just",
    "really", "much", "many", "get", "gets", "got", "one", "two", "please",
    "tell", "know", "could", "might", "shall", "yes", "okay", "thanks", "thank",
})


_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def build_bm25(texts: List[str], labels: List[str], boost: int = 3) -> BM25Okapi:
    """BM25 over text + label tokens (label repeated `boost` times = keyword field weight)."""
    return BM25Okapi([tokenize(t) + tokenize(l) * boost for t, l in zip(texts, labels)])


_VERSE = re.compile(r"\b(?:verses?|stanzas?|slokas?)\s+(\d+)\b", re.I)


def verse_numbers(text: str) -> frozenset[str]:
    """Verse numbers named in text: "verse 5", "stanza 15", "sloka 3" -> {"5", "15", "3"}."""
    return frozenset(_VERSE.findall(text))


def bm25_norm(bm25: BM25Okapi, query: str) -> np.ndarray:
    """BM25 scores for `query`, divided by the max (0 if nothing matches)."""
    s = np.asarray(bm25.get_scores(tokenize(query)), dtype=np.float32)
    m = s.max() if len(s) else 0.0
    return s / m if m > 0 else np.zeros_like(s)


@dataclass
class ChunkHit:
    uid: str
    text: str
    source_file: str
    collection_tag: str
    corpus: str                 # anchor_biased | anchor_blind
    bhagavan: bool
    qp_sim: float = 0.0         # query -> passage (AtmicEmbeddingv3)
    bm25: float = 0.0           # max-normalised BM25
    combined_score: float = 0.0   # RRF of the BM25 and embedding ranks
    label: str = ""             # untagged header: what the frontend shows on source chips
    header: str = ""            # book / chapter / narrator line (blind pool); prompt_builder shows it above the text


_meta: Optional[List[dict]] = None
_vecs: Optional[np.ndarray] = None
_ranges: dict = {}      # corpus -> (start, end) into _meta/_vecs
_bm25: dict = {}        # corpus -> BM25Okapi
_verses: List[frozenset] = []  # anchor_biased rows -> verse numbers in bm25_index
_bh_idx: np.ndarray = np.array([], dtype=int)  # rows flagged bhagavan


def _load_cache() -> None:
    """Lazily load both Layer-2 pools, vectors and BM25 indexes once."""
    global _meta, _vecs, _bh_idx
    if _meta is not None:
        return
    meta, vecs = [], []
    for corpus, fname in _CORPORA:
        start = len(meta)
        with open(os.path.join(_DATA_DIR, fname), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                vecs.append(r.pop("embedding"))
                r["corpus"] = corpus
                meta.append(r)
        _ranges[corpus] = (start, len(meta))
    _vecs = np.asarray(vecs, dtype=np.float32)
    boost = getattr(cfg, "bm25_keyword_boost", 3)
    for corpus, (a, b) in _ranges.items():
        _bm25[corpus] = build_bm25([m["text"] for m in meta[a:b]], [m.get("bm25_index", "") for m in meta[a:b]], boost)
    a, b = _ranges["anchor_biased"]
    _verses[:] = [verse_numbers(m.get("bm25_index", "")) for m in meta[a:b]]
    _meta = meta
    _bh_idx =np.array([i for i, m in enumerate(meta) if m.get("bhagavan")], dtype=int)
    logger.info("Layer2 loaded: %d records, vecs %s", len(meta), _vecs.shape)


_kw_by_id: dict = {}


def keywords_of(uid: str) -> list:
    """A Layer-2 chunk's `keywords` field."""
    if not _kw_by_id and _meta:
        _kw_by_id.update((m["id"], m.get("keywords", [])) for m in _meta)
    return _kw_by_id.get(uid, [])


_bh_by_id: dict = {}


def is_bhagavan(uid: str) -> bool:
    """Whether a Layer-2 chunk holds Bhagavan's own words (its `bhagavan` flag)."""
    if not _bh_by_id and _meta:
        _bh_by_id.update((m["id"], bool(m.get("bhagavan"))) for m in _meta)
    return _bh_by_id.get(uid, False)


def _hit(i: int) -> ChunkHit:
    m = _meta[i]
    uid = m["id"]
    src = uid.split("::")[0]
    header = m.get("header", "")
    if header and src == "RAG_arunachala.jsonl":   # verses name other shrines; stop them being read as the asked-about place
        header += f" [{m.get('bm25_index', '')}; traditional mythology, not Bhagavan's own words; describes only what the passage itself names; do not transfer it to anything else]"
    return ChunkHit(uid=uid, text=m["text"], source_file=src, collection_tag=src.replace("RAG_", "").replace(".jsonl", ""),
                    corpus=m["corpus"], bhagavan=bool(m.get("bhagavan")), header=header, label=m.get("header", ""))


def _rrf(*rankings: List[int], k: int) -> dict:
    out: dict = {}
    for r in rankings:
        for pos, i in enumerate(r, start=1):
            out[i] = out.get(i, 0.0) + 1.0 / (k + pos)
    return out


def _hybrid(corpus: str, qp: np.ndarray, bm_query: str, query: str, levels, top_k: int) -> Tuple[List[ChunkHit], np.ndarray]:
    """One pool: RRF of the BM25 and Nandi-embedding rankings (each 50 deep) after the keyword filter, best `top_k`."""
    a, b = _ranges[corpus]
    bm = bm25_norm(_bm25[corpus], bm_query)
    qv = verse_numbers(query)
    if corpus == "anchor_biased" and qv:  # named verse: extra BM25 weight on chunks labelled with that verse number
        bm = bm + cfg.chunk_verse_boost * bm * np.array([bool(qv & v) for v in _verses])
    kw = [m.get("keywords", ()) for m in _meta[a:b]] if levels else []
    keys = keywords.pool_keys(levels, kw)
    by_bm = [int(j) for j in keywords.matched_first(np.argsort(-bm), keys, kw)[:50] if bm[j] > 0 or (keys and keys.intersection(kw[j]))]
    by_emb = [int(j) for j in keywords.matched_first(np.argsort(-qp[a:b]), keys, kw)[:50]]
    fused = _rrf(by_bm, by_emb, k=cfg.rrf_k)
    order = keywords.matched_first(np.array(sorted(fused, key=fused.get, reverse=True), dtype=int), keys, kw)
    hits = []
    for j in order[:top_k]:
        h = _hit(a + j)
        h.qp_sim, h.bm25, h.combined_score = float(qp[a + j]), float(bm[j]), fused[j]
        hits.append(h)
    return hits, bm


def retrieve_chunks(query: str, keyword_query: Optional[str] = None) -> Tuple[List[ChunkHit], List[ChunkHit], Optional[ChunkHit]]:
    """
    Returns (biased_top10, blind_top10, bhagavan_top). Synchronous / CPU-bound. Nothing but the query is embedded
    at runtime. `keyword_query` (default: the query) is the text whose keywords set the base: on a follow-up,
    retrieve_v2 passes the earlier question's topic when the follow-up names none.
    """
    _load_cache()
    if not _meta:
        return [], [], None

    q = np.array(embedder.embed_query(query), dtype=np.float32)
    if q.shape[0] != _vecs.shape[1]:
        raise RuntimeError(f"AtmicEmbeddingv3 returns {q.shape[0]}-dim vectors but layer-2 vectors are {_vecs.shape[1]}-dim")
    qp = _vecs @ q
    bm_query = expansion.expand(query)
    levels = keywords.query_keys(keyword_query or query) if cfg.keyword_first else []   # only chunks naming them are scored
    biased, bm_b = _hybrid("anchor_biased", qp, bm_query, query, levels, cfg.chunk_step2_top_k)
    blind, bm_l = _hybrid("anchor_blind", qp, bm_query, query, levels, cfg.chunk_blind_top_k)

    bhagavan = None
    if len(_bh_idx):
        _kw = [m.get("keywords", ()) for m in _meta] if levels else []
        keys = keywords.pool_keys(levels, [_kw[i] for i in _bh_idx]) if levels else set()
        i = int(keywords.matched_first(_bh_idx[np.argsort(-qp[_bh_idx])], keys, _kw)[0])
        bhagavan = _hit(i)
        bhagavan.qp_sim = float(qp[i])
        corpus = _meta[i]["corpus"]   # max-normalised BM25 within its own pool, for retriever's relevance gate
        bhagavan.bm25 = float((bm_b if corpus == "anchor_biased" else bm_l)[i - _ranges[corpus][0]])
    return biased, blind, bhagavan

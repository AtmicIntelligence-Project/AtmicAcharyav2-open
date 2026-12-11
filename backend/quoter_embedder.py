"""
Quoter Embedder — AtmicQuoterv1
Module-level singleton, mirrors embedder.py's loading/async pattern.

Used only by citation_retriever.py (Step 1 of the retrieval pipeline) to
embed data/citation/RAG_citation.json's `rag_text` field and the sanitised
query, at 70% weight in the citation scoring blend.

ASSUMPTION (verify against the AtmicQuoterv1 model card before running the
precompute script): loaded as a plain SentenceTransformer with no query/
passage prefix, since citations are matched query-text against a synthesized
rag_text field rather than a strict query/passage pair. If AtmicQuoterv1
turns out to expect asymmetric prefixes, add them here the same way
embedder.py does for the E5 convention.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

import torch
from sentence_transformers import SentenceTransformer

from config import cfg

logger = logging.getLogger(__name__)

_model: Optional[SentenceTransformer] = None


def _get_device() -> str:
    """CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model() -> SentenceTransformer:
    """Load the AtmicQuoterv1 model once at startup."""
    global _model
    if _model is not None:
        return _model

    device = _get_device()
    logger.info("Loading quoter model %s on %s", cfg.citation_quoter_model, device)

    _model = SentenceTransformer(
        cfg.citation_quoter_model,
        device=device,
        token=cfg.hf_api_token or None,
    )
    logger.info("Quoter model loaded successfully")
    return _model


def embed_query(text: str) -> list[float]:
    """Encode a query string -> L2-normalised vector. Synchronous."""
    model = load_model()
    vec = model.encode(text, normalize_embeddings=True)
    return vec.tolist()


async def embed_query_async(text: str) -> list[float]:
    """Async wrapper for embed_query() — runs in a thread pool."""
    return await asyncio.to_thread(embed_query, text)


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Batch-encode passage strings -> L2-normalised vectors. Precompute-script use."""
    model = load_model()
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    return vecs.tolist()

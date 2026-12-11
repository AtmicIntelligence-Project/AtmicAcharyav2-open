"""
Embedder — EmbeddingNandi-450M (FrontiersMind, 1024-dim; replaced AtmicEmbeddingv3 / multilingual-e5-large)
Module-level singleton. Device is auto-selected at startup: CUDA → CPU.

Also used directly (not just via pipeline.py) as the general-purpose
AtmicEmbeddingv2 embedder for retrieval Steps 1b/2 in citation_retriever.py
and chunk_retriever.py — this is the same singleton, no separate module.

CRITICAL:
  - Queries: embed_query (encode_query adds the model's search-query prompt)
  - Passages: embed_passages (encode_document adds the document prompt). Ingestion, plus the one query-time use below.
  - Needs sentence-transformers >= 6.1 and transformers >= 5.20 (custom model code).

Changes:
  N3:  Removed os.environ["HF_TOKEN"] = cfg.hf_api_token.
       This wrote the API token into the process environment, making it
       visible to any third-party library running in the same process.
       The token is already passed directly via the `token=` kwarg to
       SentenceTransformer on the same line — the env var was redundant.
  N6:  Added embed_query_async() — an async wrapper that runs embed_query
       in a thread pool via asyncio.to_thread(). On CPU inference (which
       is the default HF deployment path), model.encode() can take
       200–500ms and blocks the event loop if called directly from an
       async handler. All callers in pipeline.py and db.py should use
       embed_query_async() instead of embed_query() at inference time.
       embed_query() is retained for synchronous contexts (tests, scripts,
       ingestion pipelines).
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
    """Load the embedding model once at startup."""
    global _model
    if _model is not None:
        return _model

    device = _get_device()
    logger.info("Loading embedding model %s on %s", cfg.embedding_model, device)

    # N3 fix: token passed only via the kwarg — no longer written to os.environ.
    # Writing to os.environ["HF_TOKEN"] exposed the secret to all code in the
    # process; the kwarg passes it only to SentenceTransformer's download call.
    _model = SentenceTransformer(
        cfg.embedding_model,
        device=device,
        token=cfg.hf_api_token or None,
        trust_remote_code=True,                   # EmbeddingNandi ships its encoder code; pinned to a revision
        revision=cfg.embedding_revision or None,
    )
    _model.max_seq_length = 512                   # passages and questions (the model allows 32K)
    logger.info("Embedding model loaded successfully (dim=%d)", cfg.embedding_dim)
    return _model


def embed_query(text: str) -> list[float]:
    """
    Encode a query string → L2-normalised 1024-dim vector.
    Prepends the mandatory E5 'query: ' prefix.

    Synchronous. Use embed_query_async() from async handlers.
    """
    model = load_model()
    vec = model.encode_query(text, normalize_embeddings=True)   # EmbeddingNandi's search-query task prompt
    return vec.tolist()


async def embed_query_async(text: str) -> list[float]:
    """
    N6: Async wrapper for embed_query().

    Runs the CPU-blocking model.encode() call in a thread pool via
    asyncio.to_thread(), freeing the event loop to handle other requests
    (heartbeats, health checks, concurrent queries) while inference runs.

    Use this in all async pipeline and DB functions at inference time.
    embed_query() is retained for synchronous callers (scripts, tests,
    ingestion pipelines) where no event loop is running.
    """
    return await asyncio.to_thread(embed_query, text)


def embed_passages(texts: list[str]) -> list[list[float]]:
    """
    Encode passage strings → L2-normalised vectors. Prepends the mandatory E5 'passage: ' prefix.
    Ingestion, plus one query-time use: chunk_retriever.retrieve_by_passage embeds a stretch of the
    conversation as a passage (passage-passage search). Never embed a question with it: use embed_query.
    """
    model = load_model()
    vecs = model.encode_document(texts, normalize_embeddings=True)   # its document prompt
    return vecs.tolist()
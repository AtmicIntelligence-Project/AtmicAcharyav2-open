"""
Reranker — the AtmicReRanker cross-encoder (monoBERT), scored locally.

Loaded once at process startup (module-level singleton), used by both:
  - citation_retriever.py (rerank the Layer-1 candidates -> top 2)
  - retriever.py's retrieve_v2() (rerank the Layer-2 candidates)

BertForSequenceClassification (num_labels=2). score_pairs() returns softmax P(relevant) in [0, 1]; these
feed the reliability bands.
"""


from __future__ import annotations

import logging
from typing import Optional

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from config import cfg

logger = logging.getLogger(__name__)

# Candidates are scored shortest first in batches of 4: a batch is padded to its longest passage, so one
# 400-token passage in a batch of 20 made every pair cost 400 tokens. Same scores, 31% faster on CPU
# (60 batch questions, identical chunks and quotes).
_BATCH = 4
_model = None
_tokenizer = None


def _get_device() -> str:
    """MPS > CPU."""
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model():
    """Load the AtmicReRanker cross-encoder once at startup."""
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    device = _get_device()
    logger.info("Loading reranker model %s on %s", cfg.reranker_model, device)

    conf = BertConfig.from_pretrained(cfg.reranker_model, num_labels=2, token=cfg.hf_api_token or None)
    _model = BertForSequenceClassification.from_pretrained(
        cfg.reranker_model, config=conf, token=cfg.hf_api_token or None,
    )
    _tokenizer = BertTokenizerFast.from_pretrained(cfg.reranker_model, token=cfg.hf_api_token or None)
    _model = _model.to(device).eval()

    logger.info("Reranker model loaded successfully")
    return _model, _tokenizer


def score_pairs(query: str, candidates: list[str]) -> list[float]:
    """(query, candidate) scores: softmax(logits)[:, 1] in [0, 1], in the order of candidates.
    Synchronous: wrap in asyncio.to_thread from async code."""
    return _score_local(query, candidates) if candidates else []


def _score_local(query: str, candidates: list[str]) -> list[float]:
    """Local model. Truncates the passage only (max 512 tokens); pairs go shortest first, _BATCH per batch."""
    model, tokenizer = load_model()
    device = next(model.parameters()).device
    order = sorted(range(len(candidates)), key=lambda i: len(candidates[i]))
    scores = [0.0] * len(candidates)
    for s in range(0, len(order), _BATCH):
        idx = order[s:s + _BATCH]
        enc = tokenizer(
            [[query, candidates[i]] for i in idx],
            padding=True, truncation="only_second", max_length=512, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        for i, p in zip(idx, logits.softmax(-1)[:, 1].cpu().tolist()):
            scores[i] = p
    return scores


def warmup() -> bool:
    """Eagerly load the model. Call once at process startup (main.py lifespan)."""
    try:
        load_model()
        return True
    except Exception:
        logger.warning("Reranker model failed to load.", exc_info=True)
        return False

"""
RAGPipeline — sequential inference pipeline.

Changes in this version:
  Feature 1: ModelLoadingError from llm.py is caught specifically at Step 9.
             Returns a user-facing "model loading, please retry in a few
             seconds" message instead of the generic fallback text. All other
             exceptions still return the generic fallback.
  OOS check and quote retrieval removed from the pipeline.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import re
import time

import numpy as np

try:
    import embedder
except Exception:
    embedder = None  # type: ignore

try:
    import retriever
except Exception:
    retriever = None  # type: ignore

try:
    import llm
    from llm import ModelLoadingError
except Exception:
    llm = None              # type: ignore
    ModelLoadingError = Exception  # type: ignore

import chunk_fit
import smalltalk
import token_firewall
import glossary
from prompt_builder import EMOTION, build_claude_prompt, build_phi3_prompt
import postprocess
from db import (
    PipelineLogger,
    cache_lookup,
    write_conversation,
)
from config import cfg

try:
    import topic as topic_mod
except Exception:
    topic_mod = None  # type: ignore
try:
    from db import set_conversation_topic
except Exception:
    set_conversation_topic = None  # type: ignore

logger = logging.getLogger(__name__)

# User-facing message when HF endpoint is unavailable after all retries
_MODEL_LOADING_MESSAGE = (
    "The model is currently loading. Please wait a few seconds and try again."
)
_BUSY_MESSAGE = (
    "Many people are asking questions right now. Please wait a minute and try again."
)


class QueueBusy(Exception):
    """Generation waiting room is full, or the wait timed out."""


# Caps in-flight HF calls so extra users wait here instead of inside HF (where they
# hit proxy timeouts and retry). Cache hits and glossary
# answers return before Step 9, so they never queue.
# ponytail: per-process; fine for the single uvicorn worker, move to Redis if workers are added.
_gen_sem = asyncio.Semaphore(cfg.gen_max_inflight)
_gen_waiting = 0


async def _generate_queued(prompt: str):
    global _gen_waiting
    if _gen_sem.locked():                       # all slots busy: join the waiting room
        if _gen_waiting >= cfg.gen_max_waiting:
            raise QueueBusy
        _gen_waiting += 1
        try:
            await asyncio.wait_for(_gen_sem.acquire(), cfg.gen_queue_timeout_s)
        except asyncio.TimeoutError:
            raise QueueBusy from None
        finally:
            _gen_waiting -= 1
    else:
        await _gen_sem.acquire()
    try:
        return await asyncio.to_thread(llm.generate, prompt)  # blocking HTTP + sleeps: keep off the event loop
    finally:
        _gen_sem.release()


# ==============================================================================
# N2 — Query sanitisation
# ==============================================================================

_PHI3_CONTROL = re.compile(r'<\|[^|]{1,30}\|>', re.I)
_PROMPT_HEADERS = re.compile(
    r'##\s*(?:RETRIEVED\s+CONTEXT|SOURCES|QUESTION|YOUR\s+RESPONSE)',
    re.I,
)

def _sanitize_query(query: str) -> str:
    query = token_firewall.strip(query)   # defence in depth; /query already rejects these
    query = re.sub(r'\s+', ' ', query).strip()
    return query[:500]


# ==============================================================================
# Helpers
# ==============================================================================

_CONSEC_REPEAT = re.compile(r'\b(\w+)( \1\b)+', re.I)
_PDF_NOISE     = re.compile(r'\b([A-Z])\1{3,}\b')
_ALLCAPS_LINE  = re.compile(r'^[A-Z\s\'\-\.]{10,}$', re.M)
_PAGE_NUMBERS  = re.compile(r'\b\d{1,3}\s+\d{1,3}\b')


def _sanitize_chunk(text: str) -> str:
    text = text.strip()
    text = _PDF_NOISE.sub('', text)
    text = _ALLCAPS_LINE.sub('', text)
    text = _PAGE_NUMBERS.sub('', text)
    text = _CONSEC_REPEAT.sub(r'\1', text)
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    return text.strip()   # length is handled by chunk_fit.fit_chunks / display truncation


def _pick_topic(chunks: list) -> str:
    if not chunks:
        return ""
    votes: dict[str, int] = {}
    for c in chunks:
        if c.themes:
            theme = c.themes[0]
            votes[theme] = votes.get(theme, 0) + 1
    if not votes:
        return ""
    return max(votes, key=votes.get)


def _build_response(
    answer: str,
    chunks: list,
    reliability: float = 0.0,
    reliability_label: str = "",
    latency_ms: int = 0,
    topic: str = "",
    is_cached: bool = False,
    parts: dict | None = None,
) -> dict:
    """
    Feature 3: chunks include all fields needed for the source panel
    (text, collection, source_file, rrf_score, themes, chunk_id).
    `parts` is postprocess.build_final_response(): the structured quote /
    explanation / reliability fields; `answer` is its combined markdown text.
    """
    chunk_dicts = []
    cap = max(cfg.claude_chunks_single, cfg.claude_chunks_multi + 1) if cfg.llm_provider == "claude" else 3
    shown = [c for c in chunks if not (cfg.llm_provider == "claude" and getattr(c, "is_ledger", False))]
    for c in shown[:cap]:   # Feature 3: the chunks the answer used, for the source panel (3; with Claude 4; the ledger goes only to Claude)
        chunk_dicts.append({
            "text":        getattr(c, "display_text", "") or c.text,
            "collection":  c.collection,
            "source_file": c.source_file,
            "source_label": getattr(c, "source_label", ""),
            "rrf_score":   c.rrf_score,
            "themes":      c.themes,
            "chunk_id":    c.chunk_id,
        })
    resp = {
        "answer":            parts["text"] if parts else answer,
        "chunks":            chunk_dicts,
        "confidence":        reliability,
        "reliability":       reliability_label,
        "reliability_score": reliability,
        "latency_ms":        latency_ms,
        "topic":             topic,
        "emotion":           EMOTION,
        "is_cached":         is_cached,
    }
    if parts:
        resp.update({k: parts[k] for k in ("quote_label", "quotes", "explanation_header", "explanation")})
    return resp


# ==============================================================================
# Pipeline
# ==============================================================================

async def _classify_topic(db_path: str, session_id: str, turn: int, vec) -> None:
    """Fire-and-forget: label the query's topic and save it. Never raises."""
    try:
        if topic_mod is None or set_conversation_topic is None:
            return
        label = await asyncio.to_thread(topic_mod.classify, vec)
        if label:
            await set_conversation_topic(db_path, session_id, turn, label)
    except Exception:
        logger.warning("topic classification failed", exc_info=True)


class RAGPipeline:
    def __init__(self, db_path: str):
        self.db_path = db_path

    async def run(
        self,
        query: str,
        session_id: str,
        user_id: str,
        turn: int,
        history: list[dict] | None = None,
        allow_publish: bool = True,
        pinned_chunks: list | None = None,
    ) -> dict:
        """pinned_chunks (utils/scripts/seed_book_cache.py): context chunks that lead the retrieved ones, which
        fill the remaining slots; the answer cache is skipped so a seeded answer is never served back."""
        pipeline_start = time.monotonic()
        log = PipelineLogger(self.db_path, session_id, user_id, turn)

        if embedder is None or retriever is None or llm is None:
            log.log("error", "missing_deps", 0, {"error": "ML dependencies not installed"})
            await log.flush()
            return _build_response(
                answer="The ML pipeline dependencies are not yet installed.",
                chunks=[], latency_ms=0,
            )

        try:
            # ── N2: Sanitise query ─────────────────────────────────────
            query = _sanitize_query(query)
            if history:
                history = [{**h, "question": token_firewall.strip(h.get("question", "")),
                            "answer": token_firewall.strip(h.get("answer", ""))} for h in history]
            if not query:
                await log.flush()
                return _build_response(answer=cfg.fallback_response_text, chunks=[], latency_ms=0)
            if (greeting := smalltalk.reply(query)) is not None:   # "Hi", "Thank you": no retrieval, no model
                log.log("smalltalk", "pass", payload={"kind": smalltalk.kind(query)})
                await log.flush()
                return {**_build_response(answer=greeting, chunks=[], latency_ms=int((time.monotonic() - pipeline_start) * 1000)),
                        "is_smalltalk": True}

            # ── Step 1: Embed ──────────────────────────────────────────
            t0 = time.monotonic()
            vec = await embedder.embed_query_async(query)

            if turn >= 2 and history:
                prev_q = next(
                    (h.get("question", "") for h in reversed(history)
                     if h.get("question", "").strip()),
                    None,
                )
                if prev_q:
                    prev_vec = await embedder.embed_query_async(prev_q)
                    vec      = np.array(vec, dtype=np.float32)
                    prev_vec = np.array(prev_vec, dtype=np.float32)
                    vec      = 0.7 * vec + 0.3 * prev_vec
                    vec      = vec / np.linalg.norm(vec)
                    vec      = vec.tolist()

            embed_ms = int((time.monotonic() - t0) * 1000)
            log.log("embed", "pass", embed_ms, {"dim": cfg.embedding_dim, "blended": turn >= 2})

            # ── Step 2: Retrieve (citation -> chunk -> Qdrant hybrid,       ──
            # ── combined + monoBERT reranked; turn-aware ledger appended) ──
            t0 = time.monotonic()
            chunks, citations = await asyncio.to_thread(retriever.retrieve_v2, query, vec, turn, history)
            retrieve_ms = int((time.monotonic() - t0) * 1000)
            log.log("retrieve", "pass", retrieve_ms, {
                "chunk_ids":   [c.chunk_id for c in chunks],
                "collections": list(set(c.collection for c in chunks)),
            })
            log.log_retrieval([*citations, *chunks])   # Layer 1 rows, then Layer 2 rows
            if pinned_chunks:
                own = [c for c in chunks if not getattr(c, "is_ledger", False)]
                ledger_chunks = [c for c in chunks if getattr(c, "is_ledger", False)]
                chunks = list(pinned_chunks) + own[: max(0, len(own) - len(pinned_chunks))] + ledger_chunks

            # Reliability: mean AtmicReRanker score over all L1 (displayed) + L2 chunks used
            reliability, reliability_label = postprocess.compute_reliability(citations, chunks)

            # ── Step 4: Sanitize chunks (skip the synthetic ledger chunk) ──
            for c in chunks:
                if not getattr(c, "is_ledger", False):
                    c.text = _sanitize_chunk(c.text)
            # Prompt chunks: over-budget chunks are split (not chopped) — see chunk_fit.
            # Phi-3's trained prompt budget: over-budget chunks are split (chunk_fit). Claude takes them whole.
            # (copies: the display truncation below edits the chunks in place)
            prompt_chunks = [copy.copy(c) for c in chunks] if cfg.llm_provider == "claude" else chunk_fit.fit_chunks(list(chunks))
            for c in chunks:   # display/source-chip text stays capped at chunk_max_chars
                if not getattr(c, "is_ledger", False):
                    c.text = postprocess.truncate_at_sentence(c.text, max_chars=cfg.chunk_max_chars) if len(c.text) > cfg.chunk_max_chars else c.text
            log.log("sanitize", "pass", payload={"chunks_sanitized": len(chunks), "prompt_chunks": len(prompt_chunks)})

            # ── Step 5a: Glossary ──────────────────────────────────────
            terms = glossary.lookup(query)
            log.log("glossary", "pass", payload={"terms_found": len(terms)})

            # ── Step 6a: Topic ─────────────────────────────────────────
            topic = _pick_topic(chunks)
            log.log("topic_match", "pass", payload={"topic": topic})

            # ── Step 6b: Cache lookup ──────────────────────────────────
            t0 = time.monotonic()
            cached_answer, _cached_conf = ((None, None) if pinned_chunks
                                           else await cache_lookup(self.db_path, query, turn, history))
            cache_ms = int((time.monotonic() - t0) * 1000)

            if cached_answer is not None:
                log.log("cache_lookup", "cache_hit", cache_ms, {"hit": True})
                await write_conversation(
                    self.db_path, session_id, user_id, turn,
                    query, cached_answer, confidence=reliability,
                    emotion=EMOTION, is_cached=True, allow_publish=allow_publish,
                )
                asyncio.create_task(_classify_topic(self.db_path, session_id, turn, vec))  # fire-and-forget
                latency_ms = int((time.monotonic() - pipeline_start) * 1000)
                await log.flush()
                return _build_response(
                    answer=cached_answer,
                    chunks=chunks,
                    reliability=reliability,
                    reliability_label=reliability_label,
                    latency_ms=latency_ms,
                    topic=topic,
                    is_cached=True,
                    parts=postprocess.build_final_response(
                        cached_answer, citations, reliability, reliability_label),
                )

            log.log("cache_lookup", "pass", cache_ms, {"hit": False})

            # ── Step 7: Build prompt ───────────────────────────────────
            if cfg.llm_provider == "claude":
                prompt = build_claude_prompt(prompt_chunks, terms, query, history, turn=turn)
                prompt_words = len(prompt["system"].split()) + len(prompt["user"].split())
            else:
                prompt = build_phi3_prompt(prompt_chunks, terms, query, history, turn=turn, mark_names=cfg.prompt_backtick_names)
                prompt_words = len(prompt.split())
            log.log("build_prompt", "pass", payload={"prompt_tokens": prompt_words, "llm": cfg.llm_provider})

            # ── Step 9: Generate ───────────────────────────────────────
            # Feature 1: ModelLoadingError caught separately from generic exceptions.
            # Returns a specific user-facing retry message rather than the generic
            # fallback, so the user knows the model is loading and when to retry.
            t0 = time.monotonic()
            try:
                raw_answer, _usage = await _generate_queued(prompt)
            except QueueBusy:
                log.log("generate", "queue_busy", int((time.monotonic() - t0) * 1000))
                await log.flush()
                return _build_response(
                    answer=_BUSY_MESSAGE,
                    chunks=chunks,
                    latency_ms=int((time.monotonic() - pipeline_start) * 1000),
                    topic=topic,
                    reliability=reliability,
                    reliability_label=reliability_label,
                )
            except ModelLoadingError as exc:
                gen_ms = int((time.monotonic() - t0) * 1000)
                log.log("generate", "model_loading", gen_ms)
                latency_ms = int((time.monotonic() - pipeline_start) * 1000)
                await log.flush()
                return _build_response(
                    answer=_MODEL_LOADING_MESSAGE,
                    chunks=chunks,
                    latency_ms=latency_ms,
                    topic=topic,
                    reliability=reliability,
                    reliability_label=reliability_label,
                )
            gen_ms = int((time.monotonic() - t0) * 1000)

            answer, coherent = postprocess.process_response(raw_answer, query)

            if not coherent:
                logger.warning(
                    "Coherence gate fail — raw %d chars, processed %d chars",
                    len(raw_answer), len(answer),
                )
                log.log("generate", "gate_fail", gen_ms, {
                    "tokens": len(raw_answer.split()), "coherent": False,
                })
                answer = cfg.fallback_response_text

            log.log("generate", "pass", gen_ms, {
                "tokens": len(answer.split()), "coherent": coherent,
            })

            # ── Step 8: Assemble & return ──────────────────────────────
            # Quotes + explanation header + reliability come from postprocess as
            # structured fields. Only the plain explanation is stored (cache /
            # ledger); a coherence-gate fallback has no quotes or reliability.
            parts = None
            if coherent:
                parts = postprocess.build_final_response(
                    answer, citations, reliability, reliability_label)

            await write_conversation(
                self.db_path, session_id, user_id, turn,
                query, answer, reliability if coherent else 0.0, EMOTION, is_cached=False,
                allow_publish=allow_publish,
            )
            asyncio.create_task(_classify_topic(self.db_path, session_id, turn, vec))  # fire-and-forget

            latency_ms = int((time.monotonic() - pipeline_start) * 1000)
            log.log("score_return", "pass", payload={
                "reliability": reliability,
                "reliability_label": reliability_label,
                "latency_ms": latency_ms,
            })
            await log.flush()

            return _build_response(
                answer=answer,
                chunks=chunks,
                reliability=reliability if coherent else 0.0,
                reliability_label=reliability_label if coherent else "",
                latency_ms=latency_ms,
                topic=topic,
                parts=parts,
            )

        except Exception as e:
            latency_ms = int((time.monotonic() - pipeline_start) * 1000)
            log.log("error", "error", latency_ms, {"error": str(e)})
            logger.exception("Pipeline error for session %s turn %d", session_id, turn)
            await log.flush()
            return _build_response(
                answer=cfg.fallback_response_text,
                chunks=[],
                latency_ms=latency_ms,
            )
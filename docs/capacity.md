# Capacity and scaling (estimates: verify with the load test)

## What one query costs
1. In the app server (CPU, in-process): embed the query (EmbeddingNandi), keyword base, score the Layer-2 and Layer-1 chunks (numpy, BM25), and the cross-encoder (AtmicReRanker) on the ~20 Layer-2 + ~10 Layer-1 candidate pairs.
2. The answer:
   - **Claude (`LLM_PROVIDER=claude`)**: one Anthropic API call, ~1,500 input and 200-400 output tokens, typically a few seconds, about **$0.0004 per answer** on Haiku 5.5. Nothing to scale or warm; the ceiling is the Anthropic account's rate limit.
   - **AtmicIntelv2 (`LLM_PROVIDER=hf`)**: one local Phi-3-mini generation (CPU / Apple MPS), slow; meant for development.
3. Small talk ("Hi", "Thank you") costs neither: it is answered before retrieval.

## Rough concurrency (Claude)
The generation step is not the bottleneck: the app server's retrieval and cross-encoder CPU are. The generation queue
(`GEN_MAX_INFLIGHT`, default 4) can be raised for Claude. Assume one question every ~60 s per active user; with
retrieval saturating a 2 vCPU server at ~1-2 queries/s, expect tens of concurrently open chat sessions. Verify with
the load test; success criterion suggestion: p95 < 20 s at N users, error rate < 1%.

## Queueing
Only generation is queued (`pipeline._generate_queued`: an `asyncio.Semaphore` plus a waiting room, `GEN_MAX_WAITING`).
When the waiting room is full or the wait passes `GEN_QUEUE_TIMEOUT_S`, the visitor gets a friendly "busy, try again"
answer. Cache hits and glossary-only answers bypass the queue.

## App-server limits to remember
- One uvicorn worker only (sessions are held in memory). Scale the app vertically (more vCPU/RAM) before adding workers; to add workers, first move session state to SQLite/Redis.
- Memory: models plus the corpus files and vectors; provision >= 8 GB and 4 vCPU for production.

## Load and stress test plan (after deploy)
Tools: `utils/tests/load/locustfile.py` (one-click session, 3-turn chat, understood, logout).
1. Smoke: 1 user, 10 min. Baseline p50/p95.
2. Load: ramp 5, 10, 15, 25 users, 15 min each; record p50/p95/p99, error rate, Anthropic 429/5xx, queue wait, CPU/RAM, SQLite lock errors.
3. Stress: ramp until error rate > 5% or p95 > 60 s; confirm 429/queue behaviour and that the app recovers.
4. Soak: 8 users for 4 h; watch memory growth, the retention sweep, DB size.
5. Abuse: run from one IP above the nginx limits; confirm 429s and no backend impact.
Run tests against production-like infra from a separate machine, off-peak, with an Anthropic spend limit set.

# Capacity and scaling (estimates; verify with the load test)

## Cost of one query
1. **App server (CPU):** embed the query, keyword filter, BM25 + embedding hybrid, and the AtmicReRanker
   cross-encoder on ~20 Layer-2 and ~10 Layer-1 candidates.
2. **Answer:** with `LLM_PROVIDER=claude`, one Anthropic call (~1,500 input, 200-400 output tokens, a few seconds,
   about $0.0004 on Haiku 5.5); the ceiling is the account's rate limit. With `hf`, a local Phi-3 mini on CPU/MPS
   (slow; for development).
3. Small talk ("Hi", "Thank you") is answered before retrieval and costs neither.

## Concurrency
Retrieval and cross-encoder CPU are the bottleneck, not generation (`GEN_MAX_INFLIGHT`, default 4, can be raised for
Claude). At ~1-2 queries/s on 2 vCPU, expect tens of concurrent chat sessions. Target: p95 < 20 s, errors < 1%.

## Queueing
Only generation is queued (`pipeline._generate_queued`: semaphore plus waiting room, `GEN_MAX_WAITING`). A full room
or a wait past `GEN_QUEUE_TIMEOUT_S` returns a friendly "busy, try again". Cache hits and glossary answers bypass it.

## Limits
- One uvicorn worker (sessions are in memory). Scale vertically first; to add workers, move sessions to SQLite/Redis.
- Memory: models, corpus and vectors; provision at least 8 GB and 4 vCPU.

## Load test (after deploy; `utils/tests/load/locustfile.py`)
1. Smoke: 1 user, 10 min.
2. Load: 5, 10, 15, 25 users, 15 min each; record p50/p95/p99, errors, Anthropic 429/5xx, queue wait, CPU/RAM.
3. Stress: ramp until errors > 5% or p95 > 60 s; confirm it recovers.
4. Soak: 8 users, 4 h; watch memory, the retention sweep, DB size.
5. Abuse: one IP above the nginx limits; confirm 429s with no backend impact.
Run from a separate machine, off-peak, with an Anthropic spend limit set.

# Load testing

`locustfile.py` models one seeker: `/auth/session` (one click, no account) -> `/query` turns 1-3 (history
carried forward) -> `/understood` -> `/auth/logout`, with 5-20 s think time between steps. It is not collected by
pytest and imports safely without locust installed.

```bash
pip install locust            # not in requirements.txt on purpose
cd utils/tests/load
```

**Never point this at production without agreeing the spend: every `/query` is a paid Anthropic call.**
Run against a staging deployment first. Guests are created per virtual user, so the
`users` table grows: use a throwaway DB.

## Scenarios

| Scenario | Command | Purpose |
|---|---|---|
| Smoke | `locust -f locustfile.py --host $HOST --headless -u 2 -r 1 -t 2m` | Journey works end to end, zero failures |
| Load (expected peak) | `locust -f locustfile.py --host $HOST --headless -u 50 -r 5 -t 15m --csv out/load` | SLO check at the planned concurrent-seeker count |
| Stress (find the knee) | `locust -f locustfile.py --host $HOST --headless -u 400 -r 10 -t 30m --csv out/stress` | Ramp 10 users/s until p95 or errors break; note the user count where it does |
| Spike | `THINK_MIN=1 THINK_MAX=3 locust -f locustfile.py --host $HOST --headless -u 200 -r 100 -t 5m` | Sudden burst (post-satsang traffic); watch recovery after |
| Soak | `locust -f locustfile.py --host $HOST --headless -u 30 -r 2 -t 8h --csv out/soak` | Leaks: memory growth, sqlite/WAL size, `_sessions` dict, open threads |

Useful env vars: `LOAD_TURNSTILE_TOKEN` (only if the bot check is on), `THINK_MIN`/`THINK_MAX`,
`LOAD_PING=0`, `LOAD_HOST`. Drop `--headless` for the interactive web UI.

## What to measure

Per endpoint, from Locust's stats (`out/*_stats.csv`, `*_stats_history.csv`):

- **Latency p50 / p95 / p99** for `POST /query (turn N)` (generation dominated; turns 2-3 add ledger + blended
  embedding), and separately for `/auth/session` (cheap: one insert, no hashing), `/understood` (embeds on cache write).
- **Error rate** overall and per endpoint (target < 1%). Locust marks two soft failures on purpose:
  `model-loading-message` (the model call failed).
- **Throughput** (req/s) at the knee; **time-to-first-failure** in the stress run.

From the server and DB while the run is going:


- **Queue depth / event-loop stall**: `/query` calls the blocking `llm.generate` on the event loop (F-01), so
  requests queue behind each generation. Measure `GET /health` latency in a second terminal during the run
  (`while true; do curl -s -o /dev/null -w '%{time_total}\n' $HOST/health; sleep 1; done`). /health p95 above
  ~200 ms means the loop is blocked. Also watch uvicorn worker CPU, thread count and default thread-pool
  saturation (`asyncio.to_thread` is used by the embedder, retriever and reranker).
- **SQLite**: `database is locked` in logs (should be zero), size of `srm_app.db` and `srm_app.db-wal`.
- **Memory (RSS) and open FDs** at start and every 30 min in the soak run; the slope should be flat. The
  in-memory `db._sessions` dict only shrinks on explicit logout, so watch its size if you expose a debug hook.
- **Session sweep**: `SELECT logout_source, COUNT(*) FROM user_sessions GROUP BY 1;` after the soak,
  `server_idle` should match abandoned virtual users.
- **Cache hit ratio**: `SELECT is_cached, COUNT(*) FROM conversations GROUP BY 1;` (the fixed THREADS make repeats
  likely; widen them to measure the cold path honestly).

## Pass criteria (suggested)

- Load: `/query` p95 < 12 s warm, error rate < 1%, zero `database is locked`, `/health` p95 < 200 ms.
- Stress: degrades gracefully (429/503 or notice, not connection resets); recovers within 2 min of ramp-down.
- Soak: RSS and WAL size flat within 10%; no growth in thread count; hf rows per query stable.

"""
SQLite Data Access Layer — Schema, startup, and all DB operations.
WAL mode enabled for safe concurrent reads during async writes.

No accounts: the users table holds a random per-visit id and nothing else, and
unlink_session() erases that id from the stored conversations when the visit ends.
purge_old_data() deletes the technical logs after cfg.log_retention_days (180).

Changes from previous version:
  - E4:  PipelineLogger now batches all step logs and flushes them in a
         single INSERT...executemany at the end of the pipeline, instead
         of opening a new DB connection per step (was 10 connections/request).
  - R5:  cache_lookup now has a semantic fallback: if no exact normalised
         match is found, it embeds the query and compares cosine similarity
         against recent cached answers (threshold 0.92) using the same
         embedding model already loaded by the pipeline.
  - Issue 4 note: _sessions dict replaced with a note pointing to Redis.
         For single-worker deployments the dict still works; the Redis
         implementation is stubbed below and can be swapped in.
  - R6:  pipeline_logs replaced with two normalised tables, adopted from
         the production Postgres reference schema in
         database/atmicacharya_schema.sql (pipeline_timings / system_events):
           - pipeline_timings holds one row per PipelineLogger.log() call
             (same data pipeline_logs held — stage + duration + payload).
           - system_events holds only the non-nominal outcomes (errors,
             gate failures, model-loading stalls, missing deps) with a
             severity and component classification, so operational
             problems can be queried without scanning every step.
         The reference schema's Postgres-only pieces (seekers/JSONB/
         pgvector) were not ported as-is — this stays SQLite, matching
         the rest of the backend, and only the relational shape that
         adds value here was adopted. PipelineLogger's public interface
         (log()/flush()) is unchanged, so pipeline.py needed no edits.
  - R7:  Three more reference tables added, each requiring the minimal
         real instrumentation to populate them (small, explicit edits in
         pipeline.py / llm.py / main.py — no schema is left empty):
           - retrievals: one row per chunk retrieved for a turn, via the
             new PipelineLogger.log_retrieval(chunks). Rather than the
             reference's separate retrieval_slots table, per-chunk source
             is captured as a `type` column (retriever.py's own
             RetrievedChunkV2.origin: "step2" flat-pool | "step3" Qdrant
             supplementary | "ledger" synthetic history chunk).
           - feedback: one row per /understood click — the frontend's
             existing "Understood" button (chat.component.ts
             confirmUnderstood()) is the only user-facing signal the app
             collects, so it is recorded as rating='up' via
             record_feedback(), called from main.py's /understood handler
             alongside the existing mark_understood().
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
import time
import uuid
from datetime import datetime, timedelta, timezone

import aiosqlite
import numpy as np

from config import cfg

logger = logging.getLogger(__name__)

# ── Schema SQL ───────────────────────────────────────────────────
_SCHEMA_SQL = """
-- No accounts. One row per anonymous visit holding nothing but the random id the
-- other tables reference: no email, no password, no profile, and no way to tell
-- that two visits came from the same person.
CREATE TABLE IF NOT EXISTS users (
    user_id    TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- One row per login/signup/guest session. logout_token_hash is the SHA-256
-- of the logout token (the JWT) the frontend sends at session end. Never store
-- the token itself. logout_timestamp NULL = still active.
CREATE TABLE IF NOT EXISTS user_sessions (
    session_id        TEXT PRIMARY KEY,
    user_id           TEXT NOT NULL REFERENCES users(user_id),
    created_at        TEXT NOT NULL DEFAULT (datetime('now')),
    logout_token_hash TEXT UNIQUE,
    logout_timestamp  TEXT,
    logout_source     TEXT CHECK (logout_source IS NULL OR
                              logout_source IN ('explicit','client_idle','server_idle'))
);
CREATE INDEX IF NOT EXISTS idx_user_sessions_user ON user_sessions (user_id);

CREATE TABLE IF NOT EXISTS conversations (
    msg_id           TEXT    PRIMARY KEY,
    -- Both set to NULL by unlink_session() when the visit ends, so a stored
    -- conversation carries no link to the session (or, through it, to an IP).
    session_id       TEXT    REFERENCES user_sessions(session_id),
    user_id          TEXT    REFERENCES users(user_id),
    turn             INTEGER NOT NULL,
    query            TEXT    NOT NULL,
    query_normalised TEXT    NOT NULL,
    answer           TEXT    NOT NULL,
    confidence       REAL,
    emotion          TEXT,
    topic            TEXT,
    is_cached        INTEGER NOT NULL DEFAULT 0,
    understood       INTEGER NOT NULL DEFAULT 0,
    -- 0 = the visitor turned off "my conversation may be published" for this visit.
    allow_publish    INTEGER NOT NULL DEFAULT 1,
    timestamp        TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_conv_session ON conversations (session_id, turn);
CREATE INDEX IF NOT EXISTS idx_conv_qnorm  ON conversations (query_normalised);
CREATE INDEX IF NOT EXISTS idx_conv_user   ON conversations (user_id);

-- R6: per-step latency, one row per PipelineLogger.log() call (was pipeline_logs).
CREATE TABLE IF NOT EXISTS pipeline_timings (
    log_id       TEXT    PRIMARY KEY,
    session_id   TEXT    NOT NULL,
    user_id      TEXT    NOT NULL REFERENCES users(user_id),
    turn         INTEGER NOT NULL,
    stage        TEXT    NOT NULL,
    outcome      TEXT    NOT NULL,
    duration_ms  INTEGER,
    payload_json TEXT,
    timestamp    TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_timings_session ON pipeline_timings (session_id, turn, stage);
CREATE INDEX IF NOT EXISTS idx_timings_stage   ON pipeline_timings (stage);

-- R6: non-nominal outcomes only (errors, gate failures, stalls, missing deps).
CREATE TABLE IF NOT EXISTS system_events (
    log_id      TEXT    PRIMARY KEY,
    session_id  TEXT    NOT NULL,
    user_id     TEXT    NOT NULL REFERENCES users(user_id),
    turn        INTEGER NOT NULL,
    event_type  TEXT    NOT NULL,
    severity    TEXT    NOT NULL DEFAULT 'info'
                CHECK (severity IN ('info','warn','error','critical')),
    component   TEXT,
    message     TEXT,
    metadata    TEXT,
    timestamp   TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_events_session  ON system_events (session_id, turn);
CREATE INDEX IF NOT EXISTS idx_events_severity ON system_events (severity);
CREATE INDEX IF NOT EXISTS idx_events_type     ON system_events (event_type);

-- One row per chunk retrieved for a turn; Layer 1 and Layer 2 chunks are
-- separate rows distinguished by layer and rank.
CREATE TABLE IF NOT EXISTS Retrievals (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id TEXT REFERENCES Users(user_id),
    turn INTEGER NOT NULL,
    layer INTEGER NOT NULL CHECK (layer IN (1, 2)),                 -- new
    rank INTEGER NOT NULL,                                          -- final chunk order within layer
    chunk_id TEXT NOT NULL,
    collection TEXT,
    type TEXT,                                                      -- step2/step3/ledger origin
    corpus TEXT,                                                    -- new: bhagavan/anchor_biased/anchor_blind/ledger
    -- Scores
    rrf_score REAL,
    step2_score REAL,
    quoter_score REAL,                                              -- new: Layer 1 AtmicQuoter
    embedding_score REAL,                                           -- new: Layer 1 AtmicEmbedding
    query_passage_score REAL,                                       -- new: Layer 2
    passage_passage_score REAL,                                     -- new: Layer 2, vs Layer 1 anchor
    rerank_score REAL,
    -- Flags
    is_anchor INTEGER NOT NULL DEFAULT 0 CHECK (is_anchor IN (0,1)),            -- new: Layer 1 C1
    display_flag INTEGER NOT NULL DEFAULT 0 CHECK (display_flag IN (0,1)),      -- new: Layer 1 display (max 2)
    next_step_flag INTEGER NOT NULL DEFAULT 0 CHECK (next_step_flag IN (0,1)),  -- new: Layer 1 next step (max 1)
    bhagavan_flag INTEGER NOT NULL DEFAULT 0 CHECK (bhagavan_flag IN (0,1)),    -- new: Layer 2
    multi_turn_flag INTEGER NOT NULL DEFAULT 0 CHECK (multi_turn_flag IN (0,1)),-- new: Layer 2
    timestamp TEXT,
    -- Business rules
    CHECK (NOT (layer = 2 AND rank = 1 AND bhagavan_flag = 1) OR corpus = 'bhagavan'),
    CHECK (NOT (layer = 2 AND rank = 3 AND multi_turn_flag = 1) OR corpus = 'ledger')
);
CREATE INDEX IF NOT EXISTS idx_retrievals_session ON Retrievals (session_id, turn, layer, rank);

-- R7: one row per /understood click — the only feedback signal collected.
CREATE TABLE IF NOT EXISTS feedback (
    id                 TEXT    PRIMARY KEY,
    session_id         TEXT    NOT NULL,
    user_id            TEXT    NOT NULL REFERENCES users(user_id),
    turn               INTEGER NOT NULL,
    rating             TEXT    NOT NULL DEFAULT 'up' CHECK (rating IN ('up','down')),
    confidence         REAL,
    emotion            TEXT,
    use_for_finetuning INTEGER NOT NULL DEFAULT 1,
    timestamp          TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_feedback_session ON feedback (session_id, turn);

-- Standalone table: one row per logout feedback submission. All fields besides
-- id/timestamp are optional — nothing is mandatory on the frontend
-- form, so a row is only written if at least one of them was given.
-- Intentionally anonymous — no user_id/session_id column, unlike every
-- other table here (see README_backend.md).
CREATE TABLE IF NOT EXISTS logout_feedback (
    id         TEXT    PRIMARY KEY,
    -- A coarse band, by choice, with nothing to tie it to: this table has no
    -- session_id or user_id column, so a row says "someone in this band rated it 4"
    -- and nothing more. Kept to see which age groups the app is working for.
    age_group  TEXT    CHECK (age_group IS NULL OR age_group IN
                        ('kid','teenager','youth','middle_age','old_age')),
    rating     INTEGER CHECK (rating IS NULL OR (rating BETWEEN 1 AND 5)),
    comment    TEXT,
    timestamp  TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_logout_feedback_timestamp ON logout_feedback (timestamp);

-- Every understood conversation (all turns up to the last understood one) as
-- one record; also the training/fine-tuning dataset. turns_json is a list of
-- {turn, query, answer, confidence, emb}; emb is the query embedding.
-- status: only 'approved' rows are served from cache; /understood writes
-- 'pending' and a reviewer approves/rejects (utils/scripts/review_cache.py).
-- reviewed_by/reviewed_at: the expert sign-off every published item must carry
-- (accuracy + no identifying or sensitive personal story). published_at is stamped
-- by utils/scripts/publish_review.py when the quarterly list is exported.
CREATE TABLE IF NOT EXISTS cached_conversations (
    id          TEXT PRIMARY KEY,
    session_id  TEXT UNIQUE,
    user_id     TEXT,
    n_turns     INTEGER NOT NULL,
    turns_json  TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending','approved','rejected')),
    reviewed_by TEXT,
    reviewed_at TEXT,
    published_at TEXT
);
"""


# ── Normalisation ────────────────────────────────────────────────
def _normalise(q: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace — deterministic cache key."""
    q = q.lower().strip()
    q = re.sub(r"[^\w\s]", "", q)
    return re.sub(r"\s+", " ", q)


# ── Initialisation ───────────────────────────────────────────────
async def init_db(db_path: str) -> None:
    """Create all tables and indexes if they don't exist. Enable WAL mode."""
    async with aiosqlite.connect(db_path) as db:
        await db.execute("PRAGMA journal_mode=WAL")
        await db.execute("PRAGMA synchronous=NORMAL")
        # OFF for the migration: it rebuilds tables that other tables reference, which
        # FK enforcement would block. Nothing is served from this connection.
        await db.execute("PRAGMA foreign_keys=OFF")
        await db.executescript(_SCHEMA_SQL)
        # Explicit BEGIN so the whole anonymisation is one transaction: SQLite rolls
        # DDL back too, so a crash (OOM, power loss) mid-rebuild leaves the database
        # exactly as it was and the next start simply retries. executescript() commits,
        # so it must stay outside this block.
        await db.execute("BEGIN")
        await _add_missing_columns(db)
        changed = await _migrate_anonymous(db)
        await db.commit()
        # A rebuilt table loses its indexes with the old one; the script re-creates them.
        await db.executescript(_SCHEMA_SQL)
        await db.execute("PRAGMA foreign_keys=ON")
        await db.commit()
        if changed:
            # Dropping a column or a table only frees the pages; the old bytes (emails,
            # password hashes) stay in the file until something reuses them. VACUUM
            # rewrites the file, so they are actually gone. Once, on the migrating start.
            await db.execute("VACUUM")
            logger.info("Anonymised: database compacted (VACUUM) so freed pages are rewritten")


async def _columns(db, table: str) -> set[str]:
    async with db.execute(f"PRAGMA table_info({table})") as cur:
        return {r[1] async for r in cur}


async def _add_missing_columns(db) -> None:
    """Columns added to existing databases after their table was first created."""
    wanted = {
        "conversations":        [("allow_publish", "INTEGER NOT NULL DEFAULT 1")],
        # Restores the band on a database migrated by the build that briefly dropped it.
        "logout_feedback":      [("age_group", "TEXT CHECK (age_group IS NULL OR age_group IN "
                                 "('kid','teenager','youth','middle_age','old_age'))")],
        "cached_conversations": [("status", "TEXT NOT NULL DEFAULT 'pending'"),
                                 ("reviewed_by", "TEXT"), ("reviewed_at", "TEXT"),
                                 ("published_at", "TEXT")],
    }
    for table, cols in wanted.items():
        have = await _columns(db, table)
        for name, decl in cols:
            if name not in have:
                await db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")


def _schema_body(table: str) -> str:
    """The column list this file declares for `table`, used to rebuild it in place."""
    m = re.search(rf"CREATE TABLE IF NOT EXISTS {table} \((.*?)\n\);", _SCHEMA_SQL,
                  re.S | re.I)
    if not m:
        raise KeyError(table)
    return m.group(1)


async def _relax_link_columns(db) -> bool:
    """Pre-anonymity databases declared conversations.session_id / user_id NOT NULL, which
    would refuse the unlink. Rebuild those two tables to this file's shape (nullable link
    columns, plus allow_publish / the reviewer columns), carrying every row over."""
    rebuilt = False
    for table in ("conversations", "cached_conversations"):
        async with db.execute(f"PRAGMA table_info({table})") as cur:
            info = [(r[1], r[3]) for r in [tuple(r) async for r in cur]]
        if not any(name in ("session_id", "user_id") and notnull for name, notnull in info):
            continue
        tmp = f"{table}_relinked"
        await db.execute(f"DROP TABLE IF EXISTS {tmp}")
        await db.execute(f"CREATE TABLE {tmp} ({_schema_body(table)})")
        shared = [c for c in await _columns(db, tmp) if c in {n for n, _ in info}]
        cols = ", ".join(shared)
        await db.execute(f"INSERT INTO {tmp} ({cols}) SELECT {cols} FROM {table}")
        await db.execute(f"DROP TABLE {table}")
        await db.execute(f"ALTER TABLE {tmp} RENAME TO {table}")
        rebuilt = True
        logger.info("Anonymised: %s rebuilt so its session link can be cleared", table)
    return rebuilt


async def _migrate_anonymous(db) -> bool:
    """Databases from the account era: drop every personal field and every link from a
    stored conversation back to the visit it came from. Idempotent.

      users            rebuilt as (user_id, created_at) — email fingerprint/ciphertext,
                       password hash, role, consent columns and the email index all go
      login_failures   dropped (nothing to log in to)
      password_resets  dropped (no passwords)
      saved_chats      dropped (a server-side chat list is a cross-session profile)
      logout_feedback  kept as it is, age band included: the table has no session or
                       visitor column, so a band on its own identifies nobody
      conversations / cached_conversations
                       session_id and user_id cleared on every pre-existing row: those
                       visits are long over, so nothing keeps the link

    Returns True when it changed something, so init_db can VACUUM once.
    """
    changed = False
    if "email" in await _columns(db, "users"):
        # DROP COLUMN cannot remove a UNIQUE column, so rebuild (init_db has FK
        # enforcement off on this connection for exactly this reason).
        await db.execute("DROP INDEX IF EXISTS idx_users_email")
        await db.execute("DROP TABLE IF EXISTS users_anon")      # left by an interrupted run
        await db.execute("CREATE TABLE users_anon (user_id TEXT PRIMARY KEY, "
                         "created_at TEXT NOT NULL DEFAULT (datetime('now')))")
        await db.execute("INSERT OR IGNORE INTO users_anon (user_id, created_at) "
                         "SELECT user_id, COALESCE(created_at, datetime('now')) FROM users")
        await db.execute("DROP TABLE users")
        await db.execute("ALTER TABLE users_anon RENAME TO users")
        changed = True
        logger.info("Anonymised: users table rebuilt without email, password or consent columns")
    for table in ("login_failures", "password_resets", "saved_chats"):
        async with db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
                              (table,)) as cur:
            if await cur.fetchone():
                changed = True
                logger.info("Anonymised: %s dropped", table)
        await db.execute(f"DROP TABLE IF EXISTS {table}")
    changed = await _relax_link_columns(db) or changed
    for table in ("conversations", "cached_conversations"):
        await db.execute(f"UPDATE {table} SET session_id = NULL, user_id = NULL "
                         "WHERE session_id IS NOT NULL OR user_id IS NOT NULL")
    return changed


async def startup_tasks(db_path: str) -> None:
    await init_db(db_path)


# ── Anonymous sessions ───────────────────────────────────────────
async def create_anon_user(db_path: str) -> str:
    """One row per visit: a random id and the time, nothing else. Not an account —
    it is never reused, never looked up by anything the visitor supplies, and the
    rows it is referenced from are unlinked from it when the visit ends."""
    user_id = str(uuid.uuid4())
    async with aiosqlite.connect(db_path) as db:
        await db.execute("INSERT INTO users (user_id, created_at) VALUES (?,?)",
                         (user_id, datetime.now(timezone.utc).isoformat()))
        await db.commit()
    return user_id


async def unlink_session(db_path: str, session_id: str) -> None:
    """End of visit: clear the session and visitor ids from everything that holds the
    visitor's own words, so a stored conversation carries no link to the session (and
    through it, to an IP or to another conversation). Called on logout and by the idle
    sweep. Idempotent."""
    async with aiosqlite.connect(db_path) as db:
        for table in ("conversations", "cached_conversations"):
            await db.execute(f"UPDATE {table} SET session_id = NULL, user_id = NULL "
                             "WHERE session_id = ?", (session_id,))
        await db.commit()


async def purge_old_data(db_path: str, days: int | None = None) -> int:
    """Delete rows older than the retention period (cfg.log_retention_days, 180 by
    CERT-In). Covers the technical logs and the sessions themselves; stored
    conversations are kept because they are already unlinked and are the corpus the
    quarterly publication is reviewed from. Returns the number of rows deleted."""
    days = cfg.log_retention_days if days is None else days
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    tables = {
        "pipeline_timings": "timestamp", "system_events": "timestamp",
        "Retrievals": "timestamp", "feedback": "timestamp",
        "logout_feedback": "timestamp",
        "user_sessions": "created_at", "users": "created_at",
    }
    n = 0
    async with aiosqlite.connect(db_path) as db:
        for table, col in tables.items():
            cur = await db.execute(f"DELETE FROM {table} WHERE {col} IS NOT NULL AND {col} < ?",
                                   (cutoff,))
            n += cur.rowcount or 0
        await db.commit()
    if n:
        logger.info("Retention: %d rows older than %d days deleted", n, days)
    return n


# ── Conversation cache (Step 6b) ─────────────────────────────────
def _cos(a, b) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / n if n else 0.0


def conversation_matches(cached_embs: list, query_embs: list, threshold: float) -> bool:
    """Hit rule: EVERY turn (prior turns + current query) must have cosine >
    threshold against the cached conversation's turn at the same position."""
    if not query_embs or len(cached_embs) < len(query_embs):
        return False
    return all(_cos(c, q) > threshold for c, q in zip(cached_embs, query_embs))


async def cache_lookup(
    db_path: str, query: str, turn: int, history: list[dict] | None = None,
) -> tuple[str | None, float | None]:
    """
    Returns (answer, confidence) on a cache hit, else (None, None).

    Whole-conversation cache: a cached conversation matches only if every
    previous turn (`history`, dicts with "question") and the current query
    each have cosine similarity > cfg.cache_cosine_threshold to the cached
    turn at the same position. The answer served is the cached turn `turn`.
    For turn > 1 the caller must pass `history`; without it there is no hit.
    """
    history = history or []
    if turn != len(history) + 1:
        return None, None

    try:
        import embedder as _embedder  # local import — avoids circular at module load
        q_embs = [
            await _embedder.embed_query_async(t)
            for t in [h["question"] for h in history] + [query]
        ]
        if turn == 1:   # pre-approved answers to the book questions (book_cache.py)
            import book_cache
            if (hit := book_cache.lookup(q_embs[0])) is not None:
                return hit
        async with aiosqlite.connect(db_path) as db:
            db.row_factory = aiosqlite.Row
            # ponytail: scans the 500 most recent cached conversations; use an ANN index if this grows
            async with db.execute(
                """SELECT turns_json FROM cached_conversations
                   WHERE n_turns >= ? AND status = 'approved'
                   ORDER BY created_at DESC LIMIT 500""",
                (turn,),
            ) as cur:
                rows = [json.loads(r["turns_json"]) async for r in cur]
        for turns in rows:
            if conversation_matches([t["emb"] for t in turns], q_embs, cfg.cache_cosine_threshold):
                hit = turns[turn - 1]
                if hit.get("confidence") is not None:
                    return hit["answer"], hit["confidence"]
    except Exception:
        logger.warning("cache lookup failed — falling through to LLM", exc_info=True)
    return None, None


async def cache_conversation(db_path: str, session_id: str, user_id: str, upto_turn: int) -> None:
    """Store turns 1..upto_turn of a session as ONE cached conversation
    (upsert per session). Called from /understood. Skips if the turns are
    not contiguous from 1. Stored as 'pending': nothing is served from cache
    until a reviewer approves it; changed turns go back to pending.

    Skipped entirely when any turn has allow_publish = 0 — the visitor turned off
    "my conversation may be published", and this table is what the quarterly
    publication and the fine-tuning set are drawn from."""
    import embedder as _embedder
    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """SELECT turn, query, answer, confidence, allow_publish FROM conversations
               WHERE session_id = ? AND turn <= ? ORDER BY turn, timestamp""",
            (session_id, upto_turn),
        ) as cur:
            by_turn = {r["turn"]: dict(r) async for r in cur}  # latest row per turn wins
    if sorted(by_turn) != list(range(1, upto_turn + 1)):
        return
    if any(not r["allow_publish"] for r in by_turn.values()):
        return
    turns = []
    for t in range(1, upto_turn + 1):
        row = by_turn.pop(t)
        row.pop("allow_publish", None)
        row["emb"] = [float(x) for x in await _embedder.embed_query_async(row["query"])]
        turns.append(row)
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """INSERT INTO cached_conversations
               (id, session_id, user_id, n_turns, turns_json, created_at)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(session_id) DO UPDATE SET
                 n_turns = excluded.n_turns, turns_json = excluded.turns_json,
                 created_at = excluded.created_at,
                 status = CASE WHEN excluded.turns_json = cached_conversations.turns_json
                               THEN cached_conversations.status ELSE 'pending' END""",
            (str(uuid.uuid4()), session_id, user_id, upto_turn, json.dumps(turns),
             datetime.now(timezone.utc).isoformat()),
        )
        await db.commit()


# ── Write Conversation (Step 10) ────────────────────────────────
async def write_conversation(
    db_path: str,
    session_id: str,
    user_id: str,
    turn: int,
    query: str,
    answer: str,
    confidence: float | None,
    emotion: str,
    is_cached: bool,
    allow_publish: bool = True,
) -> str:
    msg_id = str(uuid.uuid4())
    ts = datetime.now(timezone.utc).isoformat()
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """INSERT INTO conversations
               (msg_id, session_id, user_id, turn, query, query_normalised,
                answer, confidence, emotion, is_cached, allow_publish, timestamp)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                msg_id, session_id, user_id, turn, query, _normalise(query),
                answer, confidence, emotion, int(is_cached), int(allow_publish), ts,
            ),
        )
        await db.commit()
    return msg_id


async def set_conversation_publish(db_path: str, session_id: str, allow: bool) -> int:
    """Apply the visitor's publication choice to the WHOLE conversation.

    The switch is about the conversation, not the turn it happened to be clicked
    on. Writing it per turn meant a visitor who turned it off at turn 3 left turns
    1 and 2 marked publishable, and — worse — one who turned it off and then back
    on left a turn marked 0 forever, so cache_conversation (which refuses if any
    turn is 0) would never publish the conversation again however they set it.

    Called on every /query and again on /understood, so the last state of the
    switch is what the whole conversation carries, whenever the visitor set it
    and whether or not they ever finish.
    """
    async with aiosqlite.connect(db_path) as db:
        cur = await db.execute(
            "UPDATE conversations SET allow_publish = ? WHERE session_id = ?",
            (int(allow), session_id),
        )
        await db.commit()
        return cur.rowcount or 0


# ── Update Understood ────────────────────────────────────────────
async def get_conversation_owner(db_path: str, session_id: str, turn: int) -> str | None:
    """user_id that owns (session_id, turn), or None if no such conversation row."""
    async with aiosqlite.connect(db_path) as db:
        async with db.execute(
            "SELECT user_id FROM conversations WHERE session_id = ? AND turn = ? LIMIT 1",
            (session_id, turn),
        ) as cur:
            row = await cur.fetchone()
    return row[0] if row else None


async def mark_understood(db_path: str, session_id: str, turn: int) -> bool:
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            """UPDATE conversations SET understood = 1
               WHERE session_id = ? AND turn = ?""",
            (session_id, turn),
        )
        await db.commit()
        return cursor.rowcount > 0


# ── Feedback (R7) ─────────────────────────────────────────────────
async def record_feedback(
    db_path: str,
    session_id: str,
    user_id: str,
    turn: int,
    rating: str = "up",
    confidence: float | None = None,
    emotion: str | None = None,
) -> str:
    """Record a feedback row for a turn. Called from main.py's /understood
    handler — clicking "Understood" in the frontend is the only feedback
    signal the app collects today, so it is always rating='up'."""
    fb_id = str(uuid.uuid4())
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """INSERT INTO feedback
               (id, session_id, user_id, turn, rating, confidence, emotion, timestamp)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                fb_id, session_id, user_id, turn, rating, confidence, emotion,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        await db.commit()
    return fb_id


# ── Logout Feedback ────────────────────────────────────────────────
async def record_logout_feedback(
    db_path: str,
    age_group: str | None,
    rating: int | None,
    comment: str | None,
) -> str:
    """Record one logout feedback submission. Caller is responsible for
    only invoking this when at least one of age_group/rating/comment is
    present — nothing on the form is mandatory."""
    fb_id = str(uuid.uuid4())
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """INSERT INTO logout_feedback (id, age_group, rating, comment, timestamp)
               VALUES (?,?,?,?,?)""",
            (
                fb_id, age_group, rating, comment,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        await db.commit()
    return fb_id


# ── Pipeline Logger (E4: batched writes; R6: normalised on flush) ────
# Outcomes considered nominal — everything else becomes a system_events row.
_NOMINAL_OUTCOMES = {"pass", "cache_hit"}

# outcome -> severity, for the non-nominal rows written to system_events.
_SEVERITY_BY_OUTCOME = {
    "error":         "error",
    "missing_deps":  "critical",
    "model_loading": "warn",
    "gate_fail":     "warn",
}

# stage (step_name) -> component, mirrors the reference schema's
# system_events.component (embedding|retrieval|slm|api).
_COMPONENT_BY_STAGE = {
    "embed":        "embedding",
    "retrieve":     "retrieval",
    "cache_lookup": "cache",
    "generate":     "slm",
    "error":        "pipeline",
}


class PipelineLogger:
    """
    Collects log entries in memory during the pipeline run and flushes
    them all in a single executemany() call via flush().

    Previously each .log() call opened a new DB connection (10 per request).
    Now: 0 DB connections during the pipeline, 1 on flush at the end.

    R6: flush() writes every buffered entry to pipeline_timings, and
    additionally writes the non-nominal ones (see _NOMINAL_OUTCOMES) to
    system_events with a severity/component classification — same data,
    normalised the way the production reference schema separates timing
    from operational events.

    R7: log_retrieval(chunks) buffers one row per retrieved chunk (rank,
    chunk_id, collection, origin/type, scores) for the `retrievals` table,
    flushed alongside everything else.

    Usage (in pipeline.py):
        log = PipelineLogger(db_path, session_id, user_id, turn)
        log.log("embed", "pass", embed_ms, {...})   # sync, no await needed
        log.log_retrieval(chunks)                   # after Step 2 retrieve
        ...
        await log.flush()                            # one DB write at the end
    """

    def __init__(self, db_path: str, session_id: str, user_id: str, turn: int):
        self.db_path    = db_path
        self.session_id = session_id
        self.user_id    = user_id
        self.turn       = turn
        self._buffer: list[tuple] = []
        self._retrieval_buffer: list[tuple] = []

    def log(
        self,
        step_name: str,
        outcome: str,
        latency_ms: int | None = None,
        payload: dict | None = None,
    ) -> None:
        """Append a log entry to the in-memory buffer (synchronous, no I/O)."""
        self._buffer.append((
            str(uuid.uuid4()),
            self.session_id,
            self.user_id,
            self.turn,
            step_name,
            outcome,
            latency_ms,
            json.dumps(payload) if payload else None,
            datetime.now(timezone.utc).isoformat(),
        ))

    def log_retrieval(self, chunks: list, layer: int = 2) -> None:
        """Buffer one row per retrieved chunk for the `retrievals` table.
        `layer` is the default for chunks that carry no `layer` attribute;
        rank is counted per layer unless the chunk carries its own `rank`.
        Fields are read via getattr so a missing attribute degrades to
        NULL/0 instead of raising."""
        ts = datetime.now(timezone.utc).isoformat()
        seen: dict[int, int] = {}
        for c in chunks:
            g = lambda k, d=None: getattr(c, k, d)  # noqa: E731
            ly = g("layer", layer)
            seen[ly] = seen.get(ly, 0) + 1
            self._retrieval_buffer.append((
                str(uuid.uuid4()), self.session_id, self.user_id, self.turn,
                ly, g("rank", seen[ly]), g("chunk_id") or "", g("collection"),
                g("origin"), g("corpus"),
                g("rrf_score"), g("step2_score"), g("quoter_score"),
                g("embedding_score"), g("query_passage_score"),
                g("passage_passage_score"), g("rerank_score"),
                int(bool(g("is_anchor"))), int(bool(g("display_flag"))),
                int(bool(g("next_step_flag"))), int(bool(g("bhagavan_flag"))),
                int(bool(g("multi_turn_flag"))), ts,
            ))

    async def flush(self) -> None:
        """Write all buffered entries to pipeline_timings, plus the
        non-nominal ones to system_events and any retrieved chunks to
        retrievals, in a single transaction."""
        if not self._buffer and not self._retrieval_buffer:
            return

        events = [
            (
                log_id, session_id, user_id, turn,
                stage, _SEVERITY_BY_OUTCOME.get(outcome, "info"),
                _COMPONENT_BY_STAGE.get(stage, stage),
                outcome, payload_json, ts,
            )
            for (log_id, session_id, user_id, turn, stage, outcome,
                 _duration_ms, payload_json, ts) in self._buffer
            if outcome not in _NOMINAL_OUTCOMES
        ]

        async with aiosqlite.connect(self.db_path) as db:
            if self._buffer:
                await db.executemany(
                    """INSERT INTO pipeline_timings
                       (log_id, session_id, user_id, turn, stage, outcome,
                        duration_ms, payload_json, timestamp)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    self._buffer,
                )
            if events:
                await db.executemany(
                    """INSERT INTO system_events
                       (log_id, session_id, user_id, turn, event_type, severity,
                        component, message, metadata, timestamp)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    events,
                )
            await db.commit()
            # Separate transaction: a business-rule CHECK violation in the
            # retrievals rows must never discard the timing/event logs above.
            if self._retrieval_buffer:
                try:
                    await db.executemany(
                        """INSERT INTO retrievals
                           (id, session_id, user_id, turn, layer, rank, chunk_id,
                            collection, type, corpus, rrf_score, step2_score,
                            quoter_score, embedding_score, query_passage_score,
                            passage_passage_score, rerank_score, is_anchor,
                            display_flag, next_step_flag, bhagavan_flag,
                            multi_turn_flag, timestamp)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        self._retrieval_buffer,
                    )
                    await db.commit()
                except sqlite3.IntegrityError:
                    await db.rollback()
                    logger.error("retrievals rows rejected by constraints", exc_info=True)
        self._buffer.clear()
        self._retrieval_buffer.clear()


# ── Session Management ───────────────────────────────────────────
# Issue 4 note:
#   For single-worker deployments (one uvicorn process), the in-memory dict
#   below works correctly. For multi-worker or multi-instance deployments,
#   replace with Redis using the same interface. A Redis implementation stub
#   is provided at the bottom of this file.
#
#   To switch: set USE_REDIS_SESSIONS=true in your .env and install redis-py.

_sessions: dict[str, dict] = {}


async def register_session(session_id: str, user_id: str, db_path: str | None = None) -> None:
    _sessions[session_id] = {
        "user_id":       user_id,
        "last_activity": time.time(),
        "created_at":    time.time(),
    }
    async with aiosqlite.connect(db_path or cfg.db_path) as db:
        await db.execute(
            "INSERT OR IGNORE INTO user_sessions (session_id, user_id, created_at) VALUES (?,?,?)",
            (session_id, user_id, datetime.now(timezone.utc).isoformat()),
        )
        await db.commit()


async def record_logout(
    session_id: str, user_id: str, logout_token: str | None,
    source: str = "explicit", db_path: str | None = None,
) -> bool:
    """Store ONLY SHA-256(logout_token) plus the logout time/source on the
    session row. Idempotent: an already-explicit logout is left untouched
    (returns True); an idle stamp is upgraded by a later explicit logout.

    The visit is over, so unlink_session() also clears the session/visitor ids from
    the conversations it produced."""
    token_hash = hashlib.sha256(logout_token.encode()).hexdigest() if logout_token else None
    path = db_path or cfg.db_path
    try:
        async with aiosqlite.connect(path) as db:
            cur = await db.execute(
                """UPDATE user_sessions
                   SET logout_token_hash = ?, logout_timestamp = ?, logout_source = ?
                   WHERE session_id = ? AND user_id = ?
                     AND (logout_source IS NULL OR logout_source != 'explicit')""",
                (token_hash, datetime.now(timezone.utc).isoformat(), source, session_id, user_id),
            )
            stamped = bool(cur.rowcount)
            if not stamped:
                async with db.execute(
                    "SELECT 1 FROM user_sessions WHERE session_id = ? AND user_id = ?",
                    (session_id, user_id),
                ) as c2:
                    stamped = await c2.fetchone() is not None
            await db.commit()
    except sqlite3.IntegrityError:
        return False
    await unlink_session(path, session_id)
    return stamped


async def sweep_idle_sessions(db_path: str | None = None) -> int:
    """Stamp logout_timestamp (source 'server_idle') on sessions that have
    none and have been idle > session_idle_timeout_minutes (or are unknown to
    this process, e.g. after a restart), and unlink the conversations they
    produced. Returns the number stamped."""
    timeout = cfg.session_idle_timeout_minutes * 60
    now = time.time()
    n = 0
    async with aiosqlite.connect(db_path or cfg.db_path) as db:
        async with db.execute(
            "SELECT session_id FROM user_sessions WHERE logout_timestamp IS NULL"
        ) as cur:
            open_ids = [r[0] async for r in cur]
        for sid in open_ids:
            last = _sessions.get(sid, {}).get("last_activity")
            if last is not None and now - last <= timeout:
                continue
            ts = datetime.fromtimestamp((last + timeout) if last else now, timezone.utc)
            await db.execute(
                """UPDATE user_sessions SET logout_timestamp = ?, logout_source = 'server_idle'
                   WHERE session_id = ? AND logout_timestamp IS NULL""",
                (ts.isoformat(), sid),
            )
            for table in ("conversations", "cached_conversations"):
                await db.execute(f"UPDATE {table} SET session_id = NULL, user_id = NULL "
                                 "WHERE session_id = ?", (sid,))
            n += 1
        await db.commit()
    return n


async def set_conversation_topic(db_path: str, session_id: str, turn: int, topic: str) -> None:
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            "UPDATE conversations SET topic = ? WHERE session_id = ? AND turn = ?",
            (topic, session_id, turn),
        )
        await db.commit()


def touch_session(session_id: str) -> bool:
    if session_id in _sessions:
        _sessions[session_id]["last_activity"] = time.time()
        return True
    return False


def get_session_status(session_id: str) -> dict | None:
    s = _sessions.get(session_id)
    if not s:
        return None
    idle_seconds    = time.time() - s["last_activity"]
    timeout_seconds = cfg.session_idle_timeout_minutes * 60
    remaining       = max(0, timeout_seconds - idle_seconds)
    return {
        "active":            remaining > 0,
        "idle_seconds":      int(idle_seconds),
        "remaining_seconds": int(remaining),
        "user_id":           s["user_id"],
    }


def invalidate_session(session_id: str) -> None:
    _sessions.pop(session_id, None)


# ── Redis session stub (Issue 4 — swap in for multi-worker prod) ─
# Uncomment and set USE_REDIS_SESSIONS=true in .env to activate.
#
# import os, redis.asyncio as aioredis
# _redis: aioredis.Redis | None = None
#
# def _get_redis() -> aioredis.Redis:
#     global _redis
#     if _redis is None:
#         _redis = aioredis.from_url(os.environ["REDIS_URL"], decode_responses=True)
#     return _redis
#
# async def register_session(session_id: str, user_id: str) -> None:
#     r = _get_redis()
#     ttl = cfg.session_idle_timeout_minutes * 60
#     await r.hset(f"session:{session_id}", mapping={"user_id": user_id})
#     await r.expire(f"session:{session_id}", ttl)
#
# async def touch_session(session_id: str) -> bool:
#     r = _get_redis()
#     ttl = cfg.session_idle_timeout_minutes * 60
#     return bool(await r.expire(f"session:{session_id}", ttl))
#
# async def get_session_status(session_id: str) -> dict | None:
#     r = _get_redis()
#     ttl = await r.ttl(f"session:{session_id}")
#     if ttl < 0:
#         return None
#     data = await r.hgetall(f"session:{session_id}")
#     return {"active": ttl > 0, "remaining_seconds": ttl,
#             "idle_seconds": 0, "user_id": data.get("user_id")}
#
# async def invalidate_session(session_id: str) -> None:
#     await _get_redis().delete(f"session:{session_id}")
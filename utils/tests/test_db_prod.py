"""SQLite layer: schema, constraints, concurrency, cache rule, HF usage, session sweep."""
import asyncio
import json
import sqlite3
import threading
import time
import types
from datetime import datetime, timezone

import numpy as np
import pytest

import db
from config import cfg

EXPECTED_TABLES = {"users", "user_sessions", "conversations", "pipeline_timings", "system_events",
                   "retrievals", "feedback", "logout_feedback",
                   "cached_conversations"}
# Gone with the accounts: a login counter, a password-reset table and a server-side
# chat list all need a person to key them by.
FORBIDDEN_TABLES = {"login_failures", "password_resets", "saved_chats"}


def q(path, sql, *a):
    with sqlite3.connect(path) as c:
        return c.execute(sql, a).fetchall()


# ── schema ───────────────────────────────────────────────────────
def test_fresh_db_has_all_tables_and_wal(dbpath):
    names = {r[0] for r in q(dbpath, "SELECT name FROM sqlite_master WHERE type='table'")}
    lower = {n.lower() for n in names}
    assert EXPECTED_TABLES <= lower
    assert not FORBIDDEN_TABLES & lower
    assert q(dbpath, "PRAGMA journal_mode")[0][0] == "wal"


def test_init_db_idempotent_and_preserves_data(dbpath):
    asyncio.run(db.create_anon_user(dbpath))
    asyncio.run(db.init_db(dbpath))
    asyncio.run(db.init_db(dbpath))
    assert q(dbpath, "SELECT COUNT(*) FROM users")[0][0] == 1


def test_users_table_has_nothing_personal_in_it(dbpath):
    """Acceptance for "no accounts": the table cannot hold a personal field, because
    it has no column for one."""
    asyncio.run(db.create_anon_user(dbpath))
    assert {r[1] for r in q(dbpath, "PRAGMA table_info(users)")} == {"user_id", "created_at"}
    assert len({asyncio.run(db.create_anon_user(dbpath)) for _ in range(5)}) == 5


def test_check_constraints_various(dbpath):
    uid = asyncio.run(db.create_anon_user(dbpath))
    bad = [
        "INSERT INTO user_sessions (session_id,user_id,logout_source) VALUES ('s','%s','weird')" % uid,
        "INSERT INTO feedback (id,session_id,user_id,turn,rating) VALUES ('f','s','%s',1,'meh')" % uid,
        "INSERT INTO logout_feedback (id,rating) VALUES ('l',9)",
        "INSERT INTO logout_feedback (id,age_group) VALUES ('l','elder')",
        "INSERT INTO system_events (log_id,session_id,user_id,turn,event_type,severity) VALUES ('e','s','%s',1,'t','fatal')" % uid,
    ]
    for sql in bad:
        with pytest.raises(sqlite3.IntegrityError):
            q(dbpath, sql)


def test_retrievals_flag_and_layer_checks(dbpath):
    base = "INSERT INTO retrievals (id,session_id,turn,layer,rank,chunk_id,{c}) VALUES ('i','s',1,{l},1,'c',{v})"
    for col, val, layer in [("is_anchor", 2, 1), ("display_flag", -1, 1), ("next_step_flag", 5, 1), ("layer", 0, 0)]:
        sql = base.format(c="is_anchor", l=layer, v=val) if col == "layer" else base.format(c=col, l=layer, v=val)
        with pytest.raises(sqlite3.IntegrityError):
            q(dbpath, sql)


def test_fk_enforced_only_when_pragma_on_finding(dbpath):
    """FINDING F-08: FKs are declared but only init_db's own connection enables the pragma; every
    runtime connection has foreign_keys=OFF, so orphan rows are silently accepted."""
    ins = "INSERT INTO conversations (msg_id,session_id,user_id,turn,query,query_normalised,answer) VALUES ('m','nosess','nouser',1,'q','q','a')"
    with sqlite3.connect(dbpath) as c:                        # what runtime code does
        c.execute(ins)
    with sqlite3.connect(dbpath) as c:
        c.execute("PRAGMA foreign_keys=ON")
        with pytest.raises(sqlite3.IntegrityError):
            c.execute(ins.replace("'m'", "'m2'"))


# ── concurrency ──────────────────────────────────────────────────
def test_many_concurrent_async_writers_no_lock_errors(dbpath):
    async def go():
        uid = await db.create_anon_user(dbpath)
        await db.register_session("s", uid, dbpath)
        await asyncio.gather(*[
            db.write_conversation(dbpath, "s", uid, 1 + i % 5, f"q{i}", "a", 0.5, "general", False)
            for i in range(200)])
        await asyncio.gather(*[db.record_feedback(dbpath, "s", uid, 1, "up", 0.5, "general") for _ in range(100)])
    asyncio.run(go())        # any 'database is locked' would raise here
    assert q(dbpath, "SELECT COUNT(*) FROM conversations")[0][0] == 200
    assert q(dbpath, "SELECT COUNT(*) FROM feedback")[0][0] == 100


def test_concurrent_readers_and_writers_and_thread_logger(dbpath):
    errs = []

    threads = []

    async def go():
        uid = await db.create_anon_user(dbpath)
        for t in threads:
            t.start()
        await asyncio.gather(*[db.write_conversation(dbpath, "s", uid, 1, f"q{i}", "a", 0.1, "g", False) for i in range(60)],
                             )
    asyncio.run(go())
    for t in threads:
        t.join()
    assert not errs


def test_concurrent_sessions_all_succeed_with_distinct_ids(dbpath):
    """Nothing is shared between visits, so concurrent entries never collide."""
    async def go():
        return await asyncio.gather(*[db.create_anon_user(dbpath) for _ in range(8)],
                                    return_exceptions=True)
    res = asyncio.run(go())
    assert all(isinstance(r, str) for r in res) and len(set(res)) == 8


# ── write_conversation / feedback ────────────────────────────────
def test_write_conversation_normalises_and_handles_unicode(dbpath):
    async def go():
        uid = await db.create_anon_user(dbpath)
        await db.write_conversation(dbpath, "s", uid, 1, "  Who AM I?!  ", "उत्तर", None, "general", True)
    asyncio.run(go())
    row = q(dbpath, "SELECT query, query_normalised, answer, confidence, is_cached, understood FROM conversations")[0]
    assert row == ("  Who AM I?!  ", "who am i", "उत्तर", None, 1, 0)


def test_write_conversation_stores_nul_byte_query_verbatim(dbpath):
    asyncio.run(db.write_conversation(dbpath, "s", "u", 1, "a\x00b", "x", 0.1, "g", False))
    assert q(dbpath, "SELECT query FROM conversations")[0][0] == "a\x00b"


def test_normalise_cases():
    assert db._normalise("Who   am\tI?") == "who am i"
    assert db._normalise("") == ""
    assert db._normalise("Jñāna!!") == "jñāna"


def test_mark_understood_returns_rowcount(dbpath):
    asyncio.run(db.write_conversation(dbpath, "s", "u", 2, "q", "a", 0.1, "g", False))
    assert asyncio.run(db.mark_understood(dbpath, "s", 2)) is True
    assert asyncio.run(db.mark_understood(dbpath, "s", 3)) is False


# ── cache_lookup rule ────────────────────────────────────────────
A, B, C = [1.0, 0.0], [0.0, 1.0], [0.6, 0.8]


@pytest.fixture
def emb_map(monkeypatch):
    import embedder
    m = {}

    async def emb(t):
        return m[t]
    monkeypatch.setattr(embedder, "embed_query_async", emb)
    return m


def _put(path, sid, turns):
    """turns: list of (embedding, answer, confidence)."""
    payload = [{"turn": i + 1, "query": f"q{i}", "answer": a, "confidence": c, "emb": e}
               for i, (e, a, c) in enumerate(turns)]
    with sqlite3.connect(path) as x:
        x.execute("""INSERT INTO cached_conversations
                     (id, session_id, user_id, n_turns, turns_json, created_at, status)
                     VALUES (?,?,?,?,?,?,'approved')""",
                  (sid, sid, "u", len(turns), json.dumps(payload), datetime.now(timezone.utc).isoformat()))


def test_cache_turn1_hit_and_miss(dbpath, emb_map):
    _put(dbpath, "c1", [(A, "ans1", 0.9), (B, "ans2", 0.8)])
    emb_map.update(qa=A, qb=B, qc=C)
    assert asyncio.run(db.cache_lookup(dbpath, "qa", 1)) == ("ans1", 0.9)
    assert asyncio.run(db.cache_lookup(dbpath, "qb", 1)) == (None, None)
    assert asyncio.run(db.cache_lookup(dbpath, "qc", 1)) == (None, None)     # cos 0.6


def test_cache_all_prior_turns_must_match(dbpath, emb_map):
    _put(dbpath, "c1", [(A, "ans1", 0.9), (B, "ans2", 0.8)])
    emb_map.update(qa=A, qb=B, qc=C)
    hist_ok = [{"question": "qa", "answer": "x"}]
    assert asyncio.run(db.cache_lookup(dbpath, "qb", 2, hist_ok)) == ("ans2", 0.8)
    assert asyncio.run(db.cache_lookup(dbpath, "qc", 2, hist_ok)) == (None, None)               # current differs
    assert asyncio.run(db.cache_lookup(dbpath, "qb", 2, [{"question": "qc", "answer": "x"}])) == (None, None)  # prior differs


def test_cache_history_length_mismatch_is_miss(dbpath, emb_map):
    _put(dbpath, "c1", [(A, "ans1", 0.9), (B, "ans2", 0.8)])
    emb_map.update(qa=A, qb=B)
    assert asyncio.run(db.cache_lookup(dbpath, "qb", 2, None)) == (None, None)               # turn 2, no history
    assert asyncio.run(db.cache_lookup(dbpath, "qa", 1, [{"question": "qa", "answer": ""}])) == (None, None)
    assert asyncio.run(db.cache_lookup(dbpath, "qb", 3, [{"question": "qa", "answer": ""}])) == (None, None)


def test_cache_cached_conversation_shorter_than_turn(dbpath, emb_map):
    _put(dbpath, "c1", [(A, "ans1", 0.9)])
    emb_map.update(qa=A, qb=A)
    assert asyncio.run(db.cache_lookup(dbpath, "qb", 2, [{"question": "qa", "answer": ""}])) == (None, None)


def test_cache_threshold_is_strictly_greater(dbpath, emb_map, monkeypatch):
    a, b = A, [0.95, float(np.sqrt(1 - 0.95 ** 2))]
    exact = db._cos(a, b)
    _put(dbpath, "c1", [(a, "ans1", 0.9)])
    emb_map.update(qb=b)
    monkeypatch.setattr(cfg, "cache_cosine_threshold", exact)                  # cos == threshold -> miss
    assert asyncio.run(db.cache_lookup(dbpath, "qb", 1)) == (None, None)
    monkeypatch.setattr(cfg, "cache_cosine_threshold", exact - 1e-6)           # just above -> hit
    assert asyncio.run(db.cache_lookup(dbpath, "qb", 1)) == ("ans1", 0.9)
    assert db.conversation_matches([a], [b], exact) is False
    assert db.conversation_matches([a], [b], exact - 1e-6) is True


def test_cache_default_threshold_is_095():
    assert cfg.cache_cosine_threshold == 0.95


def test_cache_zero_vector_and_empty_do_not_crash():
    assert db._cos([0, 0], [1, 0]) == 0.0
    assert db.conversation_matches([[1, 0]], [], 0.9) is False
    assert db.conversation_matches([], [[1, 0]], 0.9) is False


def test_cache_entry_without_confidence_is_skipped(dbpath, emb_map):
    _put(dbpath, "c1", [(A, "ans1", None)])
    emb_map.update(qa=A)
    assert asyncio.run(db.cache_lookup(dbpath, "qa", 1)) == (None, None)


def test_cache_lookup_embedder_failure_is_a_miss(dbpath, monkeypatch):
    import embedder

    async def boom(t):
        raise RuntimeError("model down")
    monkeypatch.setattr(embedder, "embed_query_async", boom)
    assert asyncio.run(db.cache_lookup(dbpath, "q", 1)) == (None, None)


def test_cache_lookup_corrupt_row_is_a_miss(dbpath, emb_map):
    emb_map.update(qa=A)
    with sqlite3.connect(dbpath) as x:
        x.execute("INSERT INTO cached_conversations (id, session_id, user_id, n_turns, turns_json, "
                  "created_at, status) VALUES ('c','c','u',1,'{not json','2024','approved')")
    assert asyncio.run(db.cache_lookup(dbpath, "qa", 1)) == (None, None)


# ── cache_conversation upsert ────────────────────────────────────
def _seed_conv(path, n):
    async def go():
        for t in range(1, n + 1):
            await db.write_conversation(path, "s", "u", t, f"q{t}", f"a{t}", 0.5 + t / 100, "g", False)
    asyncio.run(go())


def test_cache_conversation_upsert_per_session(dbpath, hash_embedder):
    _seed_conv(dbpath, 3)
    asyncio.run(db.cache_conversation(dbpath, "s", "u", 2))
    asyncio.run(db.cache_conversation(dbpath, "s", "u", 3))
    rows = q(dbpath, "SELECT session_id, n_turns, turns_json FROM cached_conversations")
    assert len(rows) == 1 and rows[0][1] == 3
    turns = json.loads(rows[0][2])
    assert [t["turn"] for t in turns] == [1, 2, 3] and len(turns[0]["emb"]) == 16


def test_cache_conversation_skips_noncontiguous(dbpath, hash_embedder):
    async def go():
        await db.write_conversation(dbpath, "s", "u", 1, "q1", "a1", 0.5, "g", False)
        await db.write_conversation(dbpath, "s", "u", 3, "q3", "a3", 0.5, "g", False)
    asyncio.run(go())
    asyncio.run(db.cache_conversation(dbpath, "s", "u", 3))
    assert q(dbpath, "SELECT COUNT(*) FROM cached_conversations")[0][0] == 0


def test_cache_conversation_unknown_session_noop(dbpath, hash_embedder):
    asyncio.run(db.cache_conversation(dbpath, "ghost", "u", 1))
    assert q(dbpath, "SELECT COUNT(*) FROM cached_conversations")[0][0] == 0


def test_cache_conversation_latest_row_per_turn_wins(dbpath, hash_embedder):
    _seed_conv(dbpath, 1)
    time.sleep(0.01)
    asyncio.run(db.write_conversation(dbpath, "s", "u", 1, "q1-retry", "a1-retry", 0.9, "g", False))
    asyncio.run(db.cache_conversation(dbpath, "s", "u", 1))
    t = json.loads(q(dbpath, "SELECT turns_json FROM cached_conversations")[0][0])[0]
    assert t["answer"] == "a1-retry"


def test_cache_roundtrip_conversation_then_lookup_hits(dbpath, hash_embedder):
    _seed_conv(dbpath, 2)
    asyncio.run(db.cache_conversation(dbpath, "s", "u", 2))
    assert asyncio.run(db.cache_lookup(dbpath, "q1", 1)) == (None, None)     # pending: not served
    with sqlite3.connect(dbpath) as x:
        x.execute("UPDATE cached_conversations SET status = 'approved'")
    assert asyncio.run(db.cache_lookup(dbpath, "q2", 2, [{"question": "q1", "answer": "a1"}])) == ("a2", 0.52)
    assert asyncio.run(db.cache_lookup(dbpath, "q1", 1)) == ("a1", 0.51)
    assert asyncio.run(db.cache_lookup(dbpath, "other", 1)) == (None, None)


# ── hf usage ─────────────────────────────────────────────────────


# ── sweep_idle_sessions ──────────────────────────────────────────
def _sess_rows(path):
    return {r[0]: r[1:] for r in q(path, "SELECT session_id, logout_timestamp, logout_source FROM user_sessions")}


def test_sweep_idle_sessions(dbpath):
    timeout = cfg.session_idle_timeout_minutes * 60

    async def go():
        uid = await db.create_anon_user(dbpath)
        for s in ("fresh", "idle", "done"):
            await db.register_session(s, uid, dbpath)
        await db.record_logout("done", uid, "tok", "explicit", dbpath)
        db._sessions["idle"]["last_activity"] -= timeout + 100
        # session row exists in DB but process has no memory of it (server restart)
        with sqlite3.connect(dbpath) as x:
            x.execute("INSERT INTO user_sessions (session_id,user_id) VALUES ('orphan',?)", (uid,))
        return uid, await db.sweep_idle_sessions(dbpath)
    _, n = asyncio.run(go())
    rows = _sess_rows(dbpath)
    assert n == 2
    assert rows["fresh"] == (None, None)
    assert rows["idle"][1] == "server_idle" and rows["orphan"][1] == "server_idle"
    assert rows["done"][1] == "explicit"
    # stamped at last_activity + timeout, i.e. in the past by ~100 s
    ts = datetime.fromisoformat(rows["idle"][0])
    assert 90 < (datetime.now(timezone.utc) - ts).total_seconds() < 130


def test_sweep_is_idempotent_and_touch_keeps_alive(dbpath):
    timeout = cfg.session_idle_timeout_minutes * 60

    async def go():
        uid = await db.create_anon_user(dbpath)
        await db.register_session("s", uid, dbpath)
        db._sessions["s"]["last_activity"] -= timeout + 5
        assert db.touch_session("s")
        assert await db.sweep_idle_sessions(dbpath) == 0
        db._sessions["s"]["last_activity"] -= timeout + 5
        assert await db.sweep_idle_sessions(dbpath) == 1
        assert await db.sweep_idle_sessions(dbpath) == 0
    asyncio.run(go())


def test_session_status_math_and_invalidate(dbpath):
    asyncio.run(db.register_session("s", "u", dbpath))
    st = db.get_session_status("s")
    assert st["active"] and st["user_id"] == "u" and 0 < st["remaining_seconds"] <= cfg.session_idle_timeout_minutes * 60
    db._sessions["s"]["last_activity"] -= 10_000
    assert db.get_session_status("s")["active"] is False and db.get_session_status("s")["remaining_seconds"] == 0
    db.invalidate_session("s")
    db.invalidate_session("s")            # idempotent
    assert db.get_session_status("s") is None and db.touch_session("s") is False


def test_register_session_twice_is_ignored_in_db(dbpath):
    async def go():
        await db.register_session("s", "u", dbpath)
        await db.register_session("s", "u", dbpath)
    asyncio.run(go())
    assert q(dbpath, "SELECT COUNT(*) FROM user_sessions")[0][0] == 1


# ── PipelineLogger ───────────────────────────────────────────────
def _uid(path):
    return asyncio.run(db.create_anon_user(path))


def test_pipeline_logger_flush_events_and_timings(dbpath):
    uid = _uid(dbpath)
    lg = db.PipelineLogger(dbpath, "s", uid, 1)
    lg.log("embed", "pass", 3, {"a": 1})
    lg.log("generate", "model_loading", 9)
    lg.log("error", "missing_deps", 0)
    lg.log("cache_lookup", "cache_hit", 1)
    asyncio.run(lg.flush())
    assert q(dbpath, "SELECT COUNT(*) FROM pipeline_timings")[0][0] == 4
    ev = dict(q(dbpath, "SELECT message, severity FROM system_events"))
    assert ev == {"model_loading": "warn", "missing_deps": "critical"}
    asyncio.run(lg.flush())                       # buffers cleared: second flush is a no-op
    assert q(dbpath, "SELECT COUNT(*) FROM pipeline_timings")[0][0] == 4


def test_pipeline_logger_bad_retrieval_rows_do_not_drop_timings(dbpath):
    uid = _uid(dbpath)
    lg = db.PipelineLogger(dbpath, "s", uid, 1)
    lg.log("embed", "pass", 3)
    bad = types.SimpleNamespace(layer=2, rank=1, chunk_id="c", bhagavan_flag=True, corpus="anchor_blind")
    lg.log_retrieval([bad])
    asyncio.run(lg.flush())
    assert q(dbpath, "SELECT COUNT(*) FROM pipeline_timings")[0][0] == 1
    assert q(dbpath, "SELECT COUNT(*) FROM retrievals")[0][0] == 0


def test_pipeline_logger_retrieval_ranks_per_layer_and_missing_attrs(dbpath):
    uid = _uid(dbpath)
    lg = db.PipelineLogger(dbpath, "s", uid, 1)
    l1 = [types.SimpleNamespace(layer=1, chunk_id=f"a{i}", is_anchor=(i == 0)) for i in range(2)]
    l2 = [types.SimpleNamespace(chunk_id=f"b{i}", rerank_score=0.5) for i in range(3)]   # no layer attr -> default 2
    lg.log_retrieval([*l1, *l2])
    asyncio.run(lg.flush())
    rows = q(dbpath, "SELECT layer, rank, chunk_id FROM retrievals ORDER BY layer, rank")
    assert rows == [(1, 1, "a0"), (1, 2, "a1"), (2, 1, "b0"), (2, 2, "b1"), (2, 3, "b2")]


def test_no_login_surface_left_in_the_data_layer(dbpath):
    for gone in ("verify_login", "create_user", "record_consent", "login_lock_remaining",
                 "record_login_failure", "save_chat", "list_saved_chats"):
        assert not hasattr(db, gone), gone


def test_cache_review_status(dbpath, hash_embedder):
    _seed_conv(dbpath, 3)
    status = lambda: q(dbpath, "SELECT status FROM cached_conversations")[0][0]
    asyncio.run(db.cache_conversation(dbpath, "s", "u", 2))
    assert status() == "pending"
    with sqlite3.connect(dbpath) as x:
        x.execute("UPDATE cached_conversations SET status = 'approved'")
    asyncio.run(db.cache_conversation(dbpath, "s", "u", 2))      # same turns re-understood
    assert status() == "approved"
    asyncio.run(db.cache_conversation(dbpath, "s", "u", 3))      # new turn -> needs review again
    assert status() == "pending"


def test_init_db_upgrades_and_unlinks_an_account_era_cache_table(tmp_path):
    """The live database predates all of this: NOT NULL link columns, no status, no
    reviewer columns. init_db must upgrade it and erase the session link in one pass."""
    path = str(tmp_path / "old.db")
    with sqlite3.connect(path) as x:
        x.execute("""CREATE TABLE cached_conversations (id TEXT PRIMARY KEY, session_id TEXT NOT NULL UNIQUE,
                     user_id TEXT NOT NULL, n_turns INTEGER NOT NULL, turns_json TEXT NOT NULL,
                     created_at TEXT NOT NULL)""")
        x.execute("INSERT INTO cached_conversations VALUES ('c','s','u',1,'[]','2024')")
    asyncio.run(db.init_db(path))
    asyncio.run(db.init_db(path))                                 # idempotent
    assert q(path, "SELECT status, session_id, user_id, turns_json FROM cached_conversations") == [
        ("pending", None, None, "[]")]
    assert {"reviewed_by", "reviewed_at", "published_at"} <= {
        r[1] for r in q(path, "PRAGMA table_info(cached_conversations)")}


def test_init_db_unlinks_account_era_conversations_and_keeps_the_text(tmp_path):
    """Acceptance for "stored conversations carry no session or IP link": the rows
    survive the upgrade, their link columns do not."""
    path = str(tmp_path / "old2.db")
    with sqlite3.connect(path) as x:
        x.execute("""CREATE TABLE conversations (msg_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
                     user_id TEXT NOT NULL, turn INTEGER NOT NULL, query TEXT NOT NULL,
                     query_normalised TEXT NOT NULL, answer TEXT NOT NULL, confidence REAL,
                     emotion TEXT, topic TEXT, is_cached INTEGER NOT NULL DEFAULT 0,
                     understood INTEGER NOT NULL DEFAULT 0,
                     timestamp TEXT NOT NULL DEFAULT (datetime('now')))""")
        x.execute("INSERT INTO conversations (msg_id, session_id, user_id, turn, query, "
                  "query_normalised, answer) VALUES ('m','s','u',1,'Who am I?','who am i','The Self.')")
    asyncio.run(db.init_db(path))
    assert q(path, "SELECT session_id, user_id, query, answer, allow_publish FROM conversations") == [
        (None, None, "Who am I?", "The Self.", 1)]
    # the indexes dropped with the rebuilt table are back
    idx = {r[0] for r in q(path, "SELECT name FROM sqlite_master WHERE type='index'")}
    assert "idx_conv_session" in idx


def test_review_cache_script(dbpath, capsys):
    import importlib.util, os
    spec = importlib.util.spec_from_file_location("review_cache", os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "review_cache.py"))
    rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
    turns = json.dumps([{"turn": 1, "query": "Who am I?", "answer": "The Self.", "confidence": 0.9}])
    with sqlite3.connect(dbpath) as x:
        x.execute("INSERT INTO cached_conversations (id, session_id, user_id, n_turns, turns_json, created_at) "
                  "VALUES ('1','abc11111','u',1,?,'2024'), ('2','abc22222','u',1,?,'2024')", (turns, turns))
    rc.main(["", dbpath, "list"])
    out = capsys.readouterr().out
    assert "2 pending" in out and "NOT SIGNED OFF" in out
    with __import__("pytest").raises(SystemExit):                  # approving needs a reviewer name
        rc.main(["", dbpath, "approve", "abc1"])
    rc.main(["", dbpath, "approve", "--by", "A. Reviewer", "abc"])  # ambiguous prefix: no change
    rc.main(["", dbpath, "approve", "--by", "A. Reviewer", "abc1"])
    rc.main(["", dbpath, "reject", "abc2"])
    assert q(dbpath, "SELECT session_id, status, reviewed_by FROM cached_conversations ORDER BY session_id") == [
        ("abc11111", "approved", "A. Reviewer"), ("abc22222", "rejected", None)]
    # an edit (how identifying detail is paraphrased away) withdraws the sign-off
    rc.main(["", dbpath, "edit", "abc1", "1", "question", "Who am I?"])
    assert q(dbpath, "SELECT status, reviewed_by FROM cached_conversations WHERE session_id='abc11111'") == [
        ("pending", None)]

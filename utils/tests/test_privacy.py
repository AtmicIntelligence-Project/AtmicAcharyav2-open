"""The privacy guarantees this app is built around, as runnable checks.

  1. anonymous access, no accounts        -> test_session_prod.py
  2. minimal technical logging + 180-day retention
  3. conversation hygiene: no session or IP link on a stored conversation
  4. the publication opt-out actually stops publication
"""
import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone

import db
from config import cfg
from conftest import session_headers


def q(path, sql, *a):
    with sqlite3.connect(path) as c:
        return c.execute(sql, a).fetchall()


async def _one_turn(path, sid, uid, turn=1, allow_publish=True):
    await db.register_session(sid, uid, path)
    await db.write_conversation(path, sid, uid, turn, f"Who am I? {turn}", "The Self.",
                                0.9, "general", False, allow_publish=allow_publish)


# ── 3. stored conversations carry no session or IP link ──────────
def test_logout_unlinks_the_conversation_from_the_session(dbpath):
    async def go():
        uid = await db.create_anon_user(dbpath)
        await _one_turn(dbpath, "s1", uid)
        assert q(dbpath, "SELECT session_id, user_id FROM conversations") == [("s1", uid)]
        await db.record_logout("s1", uid, "tok", "explicit", dbpath)
    asyncio.run(go())
    # the words stay (they are the review corpus); the link to the visit does not
    assert q(dbpath, "SELECT session_id, user_id, query FROM conversations") == [
        (None, None, "Who am I? 1")]


def test_idle_sweep_unlinks_an_abandoned_session(dbpath):
    async def go():
        uid = await db.create_anon_user(dbpath)
        await _one_turn(dbpath, "s2", uid)
        db._sessions["s2"]["last_activity"] -= (cfg.session_idle_timeout_minutes + 1) * 60
        assert await db.sweep_idle_sessions(dbpath) == 1
    asyncio.run(go())
    assert q(dbpath, "SELECT session_id, user_id FROM conversations") == [(None, None)]


def test_unlink_is_idempotent_and_leaves_other_sessions_alone(dbpath):
    async def go():
        uid = await db.create_anon_user(dbpath)
        await _one_turn(dbpath, "a", uid)
        await _one_turn(dbpath, "b", uid)
        await db.unlink_session(dbpath, "a")
        await db.unlink_session(dbpath, "a")
    asyncio.run(go())
    assert {r[0] for r in q(dbpath, "SELECT session_id FROM conversations")} == {None, "b"}


def test_logout_over_the_api_unlinks(api, dbpath):
    c, _ = api
    h, b = session_headers(c)
    asyncio.run(db.write_conversation(dbpath, b["session_id"], b["user_id"], 1,
                                      "Who am I?", "The Self.", 0.9, "general", False))
    assert c.post("/auth/logout", json={"logout_token": b["token"]}).status_code == 200
    assert q(dbpath, "SELECT session_id, user_id FROM conversations") == [(None, None)]


def test_no_table_stores_an_ip_address(dbpath):
    """Nothing in the schema has a column for one: IPs are used in memory for rate
    limits and truncated in the nginx log (deploy/nginx-http.conf)."""
    for (table,) in q(dbpath, "SELECT name FROM sqlite_master WHERE type='table'"):
        cols = {r[1].lower() for r in q(dbpath, f"PRAGMA table_info({table})")}
        assert not {"ip", "ip_address", "remote_addr", "client_ip"} & cols, table


# ── 4. the publication opt-out ───────────────────────────────────
def test_opted_out_conversation_is_never_cached_for_review(dbpath, hash_embedder):
    async def go():
        uid = await db.create_anon_user(dbpath)
        await _one_turn(dbpath, "s", uid, 1, allow_publish=False)
        await db.cache_conversation(dbpath, "s", uid, 1)
    asyncio.run(go())
    assert q(dbpath, "SELECT COUNT(*) FROM cached_conversations")[0][0] == 0


def test_one_opted_out_turn_blocks_the_whole_conversation(dbpath, hash_embedder):
    async def go():
        uid = await db.create_anon_user(dbpath)
        await _one_turn(dbpath, "s", uid, 1, allow_publish=True)
        await _one_turn(dbpath, "s", uid, 2, allow_publish=False)
        await db.cache_conversation(dbpath, "s", uid, 2)
    asyncio.run(go())
    assert q(dbpath, "SELECT COUNT(*) FROM cached_conversations")[0][0] == 0


def test_opt_in_conversation_is_cached_as_pending_without_a_sign_off(dbpath, hash_embedder):
    async def go():
        uid = await db.create_anon_user(dbpath)
        await _one_turn(dbpath, "s", uid, 1)
        await db.cache_conversation(dbpath, "s", uid, 1)
    asyncio.run(go())
    assert q(dbpath, "SELECT status, reviewed_by FROM cached_conversations") == [("pending", None)]


def test_understood_respects_the_opt_out_over_the_api(api, dbpath, hash_embedder):
    c, _ = api
    h, b = session_headers(c)
    asyncio.run(db.write_conversation(dbpath, b["session_id"], b["user_id"], 1,
                                      "Who am I?", "The Self.", 0.9, "general", False,
                                      allow_publish=False))
    payload = {"session_id": b["session_id"], "turn": 1, "timestamp": "2026-10-28T00:00:00Z",
               "query": "Who am I?", "answer_snippet": "The Self.", "confidence": 0.9,
               "emotion": "general", "allow_publish": False}
    assert c.post("/understood", json=payload, headers=h).status_code == 200
    assert q(dbpath, "SELECT understood FROM conversations") == [(1,)]       # feedback still counted
    assert q(dbpath, "SELECT COUNT(*) FROM cached_conversations")[0][0] == 0


def test_query_defaults_to_publishable(api, dbpath):
    """The default is opt-in; the frontend sends the switch explicitly either way."""
    c, fp = api
    h, b = session_headers(c)
    c.post("/query", json={"query": "Who am I?", "session_id": b["session_id"], "turn": 1},
           headers=h)
    assert fp.calls[0]["allow_publish"] is True


def test_query_passes_the_opt_out_to_the_pipeline(api):
    c, fp = api
    h, b = session_headers(c)
    c.post("/query", json={"query": "Who am I?", "session_id": b["session_id"], "turn": 1,
                           "allow_publish": False}, headers=h)
    assert fp.calls[0]["allow_publish"] is False


# ── 2. 180-day retention ─────────────────────────────────────────
def _age(path, table, col, days):
    old = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with sqlite3.connect(path) as c:
        c.execute(f"UPDATE {table} SET {col} = ?", (old,))


def test_purge_deletes_logs_past_the_retention_period(dbpath):
    async def go():
        uid = await db.create_anon_user(dbpath)
        await _one_turn(dbpath, "s", uid)
        await db.record_logout_feedback(dbpath, "youth", 5, "thank you")
    asyncio.run(go())

    _age(dbpath, "logout_feedback", "timestamp", cfg.log_retention_days + 1)
    _age(dbpath, "user_sessions", "created_at", cfg.log_retention_days + 1)
    assert asyncio.run(db.purge_old_data(dbpath)) >= 2
    for table in ("logout_feedback", "user_sessions"):
        assert q(dbpath, f"SELECT COUNT(*) FROM {table}")[0][0] == 0, table


def test_purge_keeps_rows_inside_the_retention_period(dbpath):
    async def go():
        uid = await db.create_anon_user(dbpath)
        await _one_turn(dbpath, "s", uid)
        await db.record_logout_feedback(dbpath, None, 4, None)
    asyncio.run(go())
    _age(dbpath, "logout_feedback", "timestamp", cfg.log_retention_days - 1)
    assert asyncio.run(db.purge_old_data(dbpath)) == 0
    assert q(dbpath, "SELECT COUNT(*) FROM logout_feedback")[0][0] == 1


def test_retention_is_the_cert_in_period(dbpath):
    assert cfg.log_retention_days == 180


# ── 4. the quarterly publication needs a sign-off ────────────────
def _publish_script():
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("publish_review", os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "publish_review.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cached(path, cid, sid, status, by=None, at=None):
    import json as _json
    turns = _json.dumps([{"turn": 1, "query": "Who am I?", "answer": "The Self.",
                          "confidence": 0.9, "emb": [1.0, 0.0]}])
    with sqlite3.connect(path) as x:
        x.execute("""INSERT INTO cached_conversations
                     (id, session_id, user_id, n_turns, turns_json, created_at, status,
                      reviewed_by, reviewed_at)
                     VALUES (?,?,NULL,1,?,'2026-10-01T00:00:00+00:00',?,?,?)""",
                  (cid, sid, turns, status, by, at))


def test_publish_exports_only_signed_off_approved_rows(dbpath, tmp_path, capsys):
    pr = _publish_script()
    _cached(dbpath, "1", None, "approved", "A. Reviewer", "2026-10-02T00:00:00+00:00")
    _cached(dbpath, "2", None, "approved")                       # approved but not signed off
    _cached(dbpath, "3", None, "pending", "A. Reviewer", "2026-10-02T00:00:00+00:00")
    _cached(dbpath, "4", None, "rejected", "A. Reviewer", "2026-10-02T00:00:00+00:00")
    out = tmp_path / "published.json"
    pr.main([dbpath, "--out", str(out)])

    import json as _json
    items = _json.loads(out.read_text())
    assert [i["id"] for i in items] == ["1"]
    item = items[0]
    assert item["reviewed_by"] == "A. Reviewer" and item["title"] == "Who am I?"
    assert item["turns"] == [{"question": "Who am I?", "answer": "The Self.", "confidence": 0.9}]
    assert "emb" not in _json.dumps(item)                        # the query vector is dropped
    assert "no reviewer sign-off" in capsys.readouterr().err     # row 2 is reported, not published
    assert q(dbpath, "SELECT published_at FROM cached_conversations WHERE id='1'")[0][0]
    assert q(dbpath, "SELECT published_at FROM cached_conversations WHERE id='2'")[0][0] is None


def test_publish_dry_run_writes_nothing(dbpath, tmp_path):
    pr = _publish_script()
    _cached(dbpath, "1", None, "approved", "A. Reviewer", "2026-10-02T00:00:00+00:00")
    out = tmp_path / "published.json"
    pr.main([dbpath, "--out", str(out), "--dry-run"])
    assert not out.exists()
    assert q(dbpath, "SELECT published_at FROM cached_conversations")[0][0] is None


def test_published_file_in_the_repo_is_valid_and_signed_off():
    """Whatever is committed must already satisfy the acceptance rule."""
    import json as _json
    import pathlib as _p
    f = _p.Path(__file__).resolve().parents[2] / "frontend/public/published.json"
    items = _json.loads(f.read_text())
    assert isinstance(items, list)
    for it in items:
        assert it["reviewed_by"] and it["reviewed_at"] and it["turns"], it.get("id")


# ── 4. the opt-out covers the conversation, not the turn it was clicked on ──
def test_switching_the_opt_out_mid_conversation_covers_earlier_turns(dbpath):
    """Turned off at turn 3, turns 1 and 2 must stop being publishable too."""
    async def go():
        uid = await db.create_anon_user(dbpath)
        for t in (1, 2):
            await _one_turn(dbpath, "s", uid, t, allow_publish=True)
        await _one_turn(dbpath, "s", uid, 3, allow_publish=False)
        await db.set_conversation_publish(dbpath, "s", False)
    asyncio.run(go())
    assert q(dbpath, "SELECT allow_publish FROM conversations ORDER BY turn") == [(0,), (0,), (0,)]


def test_switching_it_back_on_re_enables_the_whole_conversation(dbpath, hash_embedder):
    """The bug this fixes: a turn left at 0 by an earlier change of mind used to
    block the conversation for good, because cache_conversation refuses if any
    turn is 0."""
    async def go():
        uid = await db.create_anon_user(dbpath)
        await _one_turn(dbpath, "s", uid, 1, allow_publish=True)
        await _one_turn(dbpath, "s", uid, 2, allow_publish=False)   # changed their mind
        await db.set_conversation_publish(dbpath, "s", False)
        await _one_turn(dbpath, "s", uid, 3, allow_publish=True)    # and changed it back
        await db.set_conversation_publish(dbpath, "s", True)
        await db.cache_conversation(dbpath, "s", uid, 3)
    asyncio.run(go())
    assert q(dbpath, "SELECT allow_publish FROM conversations ORDER BY turn") == [(1,), (1,), (1,)]
    assert q(dbpath, "SELECT COUNT(*) FROM cached_conversations")[0][0] == 1


def test_set_conversation_publish_touches_only_its_own_session(dbpath):
    async def go():
        uid = await db.create_anon_user(dbpath)
        await _one_turn(dbpath, "mine", uid, 1, allow_publish=True)
        await _one_turn(dbpath, "theirs", uid, 1, allow_publish=True)
        await db.set_conversation_publish(dbpath, "mine", False)
    asyncio.run(go())
    assert dict(q(dbpath, "SELECT session_id, allow_publish FROM conversations")) == {
        "mine": 0, "theirs": 1}


def test_query_applies_the_switch_to_the_whole_conversation(api, dbpath):
    """Over the API: two turns asked with it on, a third with it off, and all three
    end up off."""
    c, _ = api
    h, b = session_headers(c)
    sid = b["session_id"]
    for turn, allow in ((1, True), (2, True)):
        asyncio.run(db.write_conversation(dbpath, sid, b["user_id"], turn, f"q{turn}", "a",
                                          0.9, "general", False, allow_publish=allow))
    r = c.post("/query", json={"query": "third", "session_id": sid, "turn": 3,
                               "allow_publish": False}, headers=h)
    assert r.status_code == 200, r.text
    assert all(row[0] == 0 for row in q(dbpath, "SELECT allow_publish FROM conversations"))

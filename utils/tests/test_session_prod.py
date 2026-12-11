"""Anonymous sessions: JWT primitives, /auth/session, logout, and the no-PII guarantees."""
import asyncio
import hashlib
import sqlite3
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi import HTTPException

import db
from auth import create_token, decode_token
from config import cfg
from conftest import session_headers


# ── JWT primitives ───────────────────────────────────────────────
def test_token_roundtrip_claims():
    c = decode_token(create_token("u1", "sid1"))
    assert (c["sub"], c["sid"]) == ("u1", "sid1")
    assert c["exp"] - c["iat"] == cfg.jwt_expiry_minutes * 60


def test_token_carries_no_personal_claim():
    """Nothing is collected, so nothing personal can ride in the token."""
    c = decode_token(create_token("u1", "sid1"))
    assert set(c) == {"sub", "sid", "jti", "iat", "exp"}


def test_sid_none_by_default():
    assert decode_token(create_token("u"))["sid"] is None


def test_jti_unique_per_token():
    assert len({decode_token(create_token("u"))["jti"] for _ in range(20)}) == 20


def test_expired_token_rejected_with_message():
    t = jwt.encode({"sub": "u", "exp": datetime.now(timezone.utc) - timedelta(seconds=5)},
                   cfg.jwt_secret, algorithm=cfg.jwt_algorithm)
    with pytest.raises(HTTPException) as e:
        decode_token(t)
    assert e.value.status_code == 401 and "expired" in e.value.detail.lower()
    assert decode_token(t, verify_exp=False)["sub"] == "u"      # logout path still verifies signature


def test_tampered_payload_rejected():
    h, p, s = create_token("u").split(".")
    forged = jwt.utils.base64url_encode(b'{"sub":"admin","exp":9999999999}').decode()
    for bad in (f"{h}.{forged}.{s}", f"{h}.{p}.{s[:-2]}xx", "garbage", "", "a.b.c"):
        with pytest.raises(HTTPException) as e:
            decode_token(bad)
        assert e.value.status_code == 401


def test_wrong_secret_and_none_alg_rejected():
    wrong = jwt.encode({"sub": "u"}, "other-secret-other-secret-other!", algorithm="HS256")
    none_alg = jwt.encode({"sub": "u"}, None, algorithm="none")
    for t in (wrong, none_alg):
        with pytest.raises(HTTPException):
            decode_token(t)
        with pytest.raises(HTTPException):          # verify_exp=False must not skip signature check
            decode_token(t, verify_exp=False)


def test_alg_confusion_hs512_rejected():
    t = jwt.encode({"sub": "u"}, cfg.jwt_secret, algorithm="HS512")
    with pytest.raises(HTTPException):
        decode_token(t)


# ── One click in ─────────────────────────────────────────────────
def test_session_returns_working_token(api):
    c, _ = api
    h, b = session_headers(c)
    claims = decode_token(b["token"])
    assert claims["sid"] == b["session_id"] and claims["sub"] == b["user_id"]
    assert c.get("/session/status", params={"session_id": b["session_id"]}, headers=h).json()["active"]


def test_session_response_has_no_personal_field(api):
    c, _ = api
    _, b = session_headers(c)
    assert set(b) == {"token", "user_id", "session_id"}


def test_every_visit_is_a_new_unlinked_identity(api):
    """No cross-visit link: nothing the client sends identifies a previous visit."""
    c, _ = api
    bodies = [session_headers(c)[1] for _ in range(5)]
    assert len({b["user_id"] for b in bodies}) == 5
    assert len({b["session_id"] for b in bodies}) == 5


def test_account_endpoints_are_gone(api):
    c, _ = api
    for path, body in (("/auth/login", {"email": "a@b.com", "password": "password1"}),
                       ("/auth/signup", {"email": "a@b.com", "password": "password1"}),
                       ("/auth/guest", {}),
                       ("/auth/consent", {}),
                       ("/auth/forgot", {"email": "a@b.com"}),
                       ("/auth/reset", {"token": "t", "password": "password1"})):
        # 405 when the static-file mount at "/" answers instead; either way, not routed
        assert c.post(path, json=body).status_code in (404, 405), path
    assert c.get("/saved-chats").status_code == 404


def test_users_table_holds_only_a_random_id(api, dbpath):
    """Acceptance: no table holds a user identifier tied to a real person."""
    c, _ = api
    session_headers(c)
    with sqlite3.connect(dbpath) as x:
        cols = {r[1] for r in x.execute("PRAGMA table_info(users)")}
        assert cols == {"user_id", "created_at"}
        tables = {r[0] for r in x.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert not tables & {"login_failures", "password_resets", "saved_chats"}


def test_protected_endpoints_require_bearer(api):
    c, _ = api
    assert c.get("/session/status", params={"session_id": "x"}).status_code in (401, 403)
    assert c.get("/session/status", params={"session_id": "x"},
                 headers={"Authorization": "Bearer junk"}).status_code == 401
    assert c.post("/auth/logout/feedback", json={}).status_code in (401, 403)


def test_notice_endpoint_names_version_and_contact(api):
    c, _ = api
    b = c.get("/notice").json()
    assert b["version"] == cfg.privacy_notice_version and "@" in b["contact"]


# ── Logout ───────────────────────────────────────────────────────
def _row(path, sid):
    with sqlite3.connect(path) as x:
        return x.execute("SELECT logout_token_hash, logout_timestamp, logout_source FROM user_sessions "
                         "WHERE session_id=?", (sid,)).fetchone()


def test_logout_without_authorization_header_stamps_hash_only(api, dbpath):
    c, _ = api
    _, b = session_headers(c)
    r = c.post("/auth/logout", json={"logout_token": b["token"]})     # no header (sendBeacon)
    assert r.status_code == 200
    h, ts, src = _row(dbpath, b["session_id"])
    assert h == hashlib.sha256(b["token"].encode()).hexdigest() and ts and src == "explicit"
    assert b["token"] not in open(dbpath, "rb").read().decode("latin1")   # raw token never stored


def test_logout_with_header_also_ok_and_invalidates_session(api):
    c, _ = api
    h, b = session_headers(c)
    assert c.post("/auth/logout", json={"logout_token": b["token"]}, headers=h).status_code == 200
    assert c.get("/session/status", params={"session_id": b["session_id"]}, headers=h).status_code == 404
    assert c.post("/query", headers=h, json={"query": "q", "session_id": b["session_id"], "turn": 1}).status_code == 404


def test_logout_idempotent(api, dbpath):
    c, _ = api
    _, b = session_headers(c)
    for _ in range(3):
        assert c.post("/auth/logout", json={"logout_token": b["token"]}).status_code == 200
    first = _row(dbpath, b["session_id"])
    assert c.post("/auth/logout", json={"logout_token": b["token"]}).status_code == 200
    assert _row(dbpath, b["session_id"]) == first          # timestamp not rewritten


def test_logout_with_expired_token_still_works(api, dbpath):
    c, _ = api
    _, b = session_headers(c)
    claims = decode_token(b["token"])
    old = jwt.encode({**claims, "exp": datetime.now(timezone.utc) - timedelta(hours=3)},
                     cfg.jwt_secret, algorithm="HS256")
    assert c.post("/auth/logout", json={"logout_token": old}).status_code == 200
    assert _row(dbpath, b["session_id"])[1]


def test_logout_bad_inputs(api):
    c, _ = api
    assert c.post("/auth/logout", json={"logout_token": "junk"}).status_code == 401
    assert c.post("/auth/logout", json={}).status_code == 422
    assert c.post("/auth/logout", json={"logout_token": "x" * 2049}).status_code == 422
    nosid = create_token("u")                                         # session_id None
    assert c.post("/auth/logout", json={"logout_token": nosid}).status_code == 400
    ghost = create_token("u", session_id="ghost")
    assert c.post("/auth/logout", json={"logout_token": ghost}).status_code == 404
    _, b = session_headers(c)
    assert c.post("/auth/logout", json={"logout_token": b["token"], "reason": "bogus"}).status_code == 422


def test_logout_token_of_other_session_cannot_close_it(api, dbpath):
    c, _ = api
    _, a = session_headers(c)
    forged = create_token("someone-else", session_id=a["session_id"])
    assert c.post("/auth/logout", json={"logout_token": forged}).status_code == 404
    assert _row(dbpath, a["session_id"])[1] is None


def test_logout_hash_unique_per_session_and_idle_upgrade(dbpath):
    uid = asyncio.run(db.create_anon_user(dbpath))

    async def flow():
        await db.register_session("s1", uid, dbpath)
        await db.register_session("s2", uid, dbpath)
        assert await db.record_logout("s1", uid, "tokA", "client_idle", dbpath)
        assert await db.record_logout("s1", uid, "tokB", "explicit", dbpath)        # idle -> explicit upgrade
        assert await db.record_logout("s1", uid, "tokC", "explicit", dbpath)        # idempotent, untouched
        assert await db.record_logout("s2", uid, "tokB", "explicit", dbpath) is False   # hash UNIQUE clash -> False
        assert await db.record_logout("nope", uid, "tokD", "explicit", dbpath) is False
    asyncio.run(flow())
    assert _row(dbpath, "s1")[0] == hashlib.sha256(b"tokB").hexdigest()
    assert _row(dbpath, "s1")[2] == "explicit"


def test_record_logout_null_token_allowed_multiple_times(dbpath):
    async def flow():
        uid = await db.create_anon_user(dbpath)
        for s in ("a", "b"):
            await db.register_session(s, uid, dbpath)
            assert await db.record_logout(s, uid, None, "client_idle", dbpath)   # NULL hashes don't collide
    asyncio.run(flow())


def test_logout_feedback_skip_and_store(api, dbpath):
    c, _ = api
    h, _ = session_headers(c)
    assert c.post("/auth/logout/feedback", json={"comment": "   "}, headers=h).json() == {"status": "skipped"}
    assert c.post("/auth/logout/feedback", json={"rating": 6}, headers=h).status_code == 422
    assert c.post("/auth/logout/feedback", json={"age_group": "alien"}, headers=h).status_code == 422
    assert c.post("/auth/logout/feedback", json={"rating": 5, "comment": " hi ", "age_group": "youth"},
                  headers=h).json() == {"status": "ok"}
    with sqlite3.connect(dbpath) as x:
        assert x.execute("SELECT age_group, rating, comment FROM logout_feedback").fetchall() == [
            ("youth", 5, "hi")]


def test_logout_feedback_age_band_alone_is_enough_and_stays_unattached(api, dbpath):
    """The band is kept on purpose; what makes it safe is that the row has nothing to
    attach it to, so the table must never gain a session or visitor column."""
    c, _ = api
    h, _ = session_headers(c)
    assert c.post("/auth/logout/feedback", json={"age_group": "old_age"}, headers=h).json() == {"status": "ok"}
    with sqlite3.connect(dbpath) as x:
        cols = {r[1] for r in x.execute("PRAGMA table_info(logout_feedback)")}
    assert cols == {"id", "age_group", "rating", "comment", "timestamp"}
    assert not cols & {"session_id", "user_id"}

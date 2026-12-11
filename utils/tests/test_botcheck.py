"""Bot check (Cloudflare Turnstile) on entering the app — the only gate left."""
import httpx
import pytest

import botcheck
from config import cfg


def _cloudflare(monkeypatch, answer):
    """Stub the siteverify call: answer is a dict (JSON body), an int (HTTP status) or an exception."""
    sent = []

    class Client:
        def __init__(self, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass

        async def post(self, url, data):
            assert "remoteip" not in data, "the visitor's IP must not be sent to Cloudflare"
            sent.append(data)
            if isinstance(answer, Exception):
                raise answer
            if isinstance(answer, int):
                return httpx.Response(answer, json={})
            return httpx.Response(200, json=answer)
    monkeypatch.setattr(cfg, "turnstile_secret", "secret-key")
    monkeypatch.setattr(botcheck.httpx, "AsyncClient", Client)
    return sent


def test_missing_or_rejected_token_is_refused_before_anything_happens(api, dbpath, monkeypatch):
    c, _ = api
    sent = _cloudflare(monkeypatch, {"success": False, "error-codes": ["invalid-input-response"]})
    r = c.post("/auth/session", json={})               # no token: refused without asking Cloudflare
    assert r.status_code == 400 and "human" in r.json()["detail"] and sent == []
    r = c.post("/auth/session", json={"turnstile_token": "bad"})
    assert r.status_code == 400 and sent[-1]["response"] == "bad" and sent[-1]["secret"] == "secret-key"
    import sqlite3
    with sqlite3.connect(dbpath) as x:                 # no session row was created
        assert x.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0


def test_valid_token_passes(api, monkeypatch):
    c, _ = api
    _cloudflare(monkeypatch, {"success": True})
    assert c.post("/auth/session", json={"turnstile_token": "good"}).status_code == 200


@pytest.mark.parametrize("outage", [httpx.ConnectTimeout("down"), 500])
def test_cloudflare_outage_lets_people_in(api, monkeypatch, outage):
    c, _ = api
    _cloudflare(monkeypatch, outage)
    assert c.post("/auth/session", json={"turnstile_token": "any"}).status_code == 200


def test_check_off_without_a_secret(api, monkeypatch):
    c, _ = api
    monkeypatch.setattr(cfg, "turnstile_secret", "")
    assert c.post("/auth/session").status_code == 200    # no body, no token: as before the bot check

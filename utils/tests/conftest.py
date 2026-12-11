import os
import sys

# config.Settings requires these; dummy values are enough for offline tests.
os.environ.setdefault("JWT_SECRET", "test")
os.environ.setdefault("HF_API_URL", "http://localhost")
os.environ.setdefault("HF_API_TOKEN", "test")
_here = os.path.dirname(os.path.abspath(__file__))
# parent of tests/ (holds scripts/) and, if tests live outside backend/, the backend dir itself
sys.path.insert(0, os.path.dirname(_here))
_backend = os.path.join(os.path.dirname(os.path.dirname(_here)), "backend")
if os.path.exists(os.path.join(_backend, "main.py")):
    sys.path.insert(0, _backend)


# ── shared fixtures for the offline production-risk suites ───────────────────
import asyncio  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture
def dbpath(tmp_path, monkeypatch):
    """Fresh temp sqlite db (full schema) wired into cfg."""
    import db
    from config import cfg

    path = str(tmp_path / "t.db")
    asyncio.run(db.init_db(path))
    monkeypatch.setattr(cfg, "db_path", path)
    import ratelimit
    ratelimit._hits.clear()
    db._sessions.clear()
    yield path
    db._sessions.clear()
    ratelimit._hits.clear()


@pytest.fixture
def hash_embedder(monkeypatch):
    """Deterministic fake embedder: same text -> same unit vector; no model download."""
    import hashlib

    import numpy as np
    import embedder

    def vec(text):
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).normal(size=16)
        return (v / np.linalg.norm(v)).tolist()

    async def avec(text):
        return vec(text)

    monkeypatch.setattr(embedder, "embed_query", vec)
    monkeypatch.setattr(embedder, "embed_query_async", avec)
    return vec


class FakePipeline:
    """Stands in for RAGPipeline in API tests; records calls, returns a valid response dict."""

    def __init__(self):
        self.calls = []
        self.raise_exc = None

    async def run(self, **kw):
        self.calls.append(kw)
        if self.raise_exc:
            raise self.raise_exc
        return {
            "answer": "Explanation text.", "chunks": [], "confidence": 0.8,
            "reliability": "High", "reliability_score": 0.8, "latency_ms": 5,
            "topic": "", "emotion": "general", "is_cached": False,
            "quote_label": "Q", "quotes": [], "explanation_header": "E",
            "explanation": "Explanation text.",
        }


@pytest.fixture
def api(dbpath, monkeypatch):
    """(TestClient, FakePipeline). Lifespan is skipped; llm/pipeline are fakes."""
    from types import SimpleNamespace

    from fastapi.testclient import TestClient
    import main

    fp = FakePipeline()
    monkeypatch.setattr(main, "_pipeline", fp)
    fake_llm = SimpleNamespace(call_ctx=__import__("contextvars").ContextVar("c", default=None),
                               warmup=lambda *a, **k: (True, {}))
    monkeypatch.setattr(main, "llm", fake_llm)
    client = TestClient(main.app, raise_server_exceptions=False)
    return client, fp


def session_headers(client):
    """Start an anonymous session and return (headers, body). There is nothing to
    create first and nothing to supply: one call in, one token out."""
    r = client.post("/auth/session", json={})
    assert r.status_code == 200, r.text
    b = r.json()
    return {"Authorization": f"Bearer {b['token']}"}, b


@pytest.fixture(autouse=True)
def _pin_llm_provider(monkeypatch):
    """The suite's Phi-3 prompt and passage-count tests assume llm_provider = "hf"; Claude tests set their own."""
    from config import cfg
    monkeypatch.setattr(cfg, "llm_provider", "hf")

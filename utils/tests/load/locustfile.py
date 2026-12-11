"""Locust load model for the SriRamana chat backend. NOT a pytest module (pytest only collects test_*.py, and
this file also guards its own import so `pytest tests` never fails when locust is not installed).

User journey (one virtual user = one seeker):
    guest/login -> query turn 1 -> turn 2 -> turn 3 (with history) -> understood -> logout

Run:  cd utils/tests/load && locust -f locustfile.py --host http://localhost:8000
Env:  LOAD_TURNSTILE_TOKEN        only needed if the target server has the bot check on
      THINK_MIN / THINK_MAX       think time between steps, seconds (default 5 / 20; a human reads the answer)
See README.md for load / stress / soak recipes.
"""
import os
import random

try:
    from locust import HttpUser, SequentialTaskSet, between, task
except ImportError:                                   # pragma: no cover - keeps accidental imports harmless
    HttpUser = SequentialTaskSet = object

    def between(*a, **k):
        return None

    def task(f=None, *a, **k):
        return f if callable(f) else (lambda g: g)

THINK_MIN = float(os.getenv("THINK_MIN", "5"))
THINK_MAX = float(os.getenv("THINK_MAX", "20"))

# Follow-up questions form a plausible thread: each turn builds on the previous one.
THREADS = [
    ["Who am I?", "How do I practise self-enquiry?", "What if thoughts keep arising during enquiry?"],
    ["What is the role of the guru?", "Is grace necessary for realisation?", "How should a householder practise?"],
    ["What is Arunachala?", "Why did Bhagavan call the hill his guru?", "How do I do giri pradakshina with awareness?"],
    ["What is ego?", "How is the ego destroyed?", "What remains after the ego subsides?"],
]


class SeekerJourney(SequentialTaskSet):
    token = session_id = None

    def _auth(self):
        return {"Authorization": f"Bearer {self.token}"}

    def _think(self):
        self.wait()

    def on_start(self):
        self.history = []
        self.thread = random.choice(THREADS)
        # One click in, no account. LOAD_TURNSTILE_TOKEN only matters if the bot check is on
        # for the target server; leave it unset against a server with TURNSTILE_SECRET empty.
        body = {"turnstile_token": os.getenv("LOAD_TURNSTILE_TOKEN", "")}
        with self.client.post("/auth/session", json=body, name="POST /auth/session",
                              catch_response=True) as r:
            self._take_session(r)

    def _take_session(self, r):
        if r.status_code != 200:
            r.failure(f"session start failed {r.status_code}")
            self.interrupt(reschedule=False)
            return
        b = r.json()
        self.token, self.session_id = b["token"], b["session_id"]

    def _ask(self, turn):
        payload = {"query": self.thread[turn - 1], "session_id": self.session_id, "turn": turn,
                   "history": self.history or None}
        with self.client.post("/query", json=payload, headers=self._auth(), name=f"POST /query (turn {turn})",
                              catch_response=True, timeout=200) as r:
            if r.status_code != 200:
                return r.failure(f"HTTP {r.status_code}")
            data = r.json()
            if data.get("notice"):                    # surfaced as its own failure bucket
                r.failure("fallback-notice")
            elif "currently loading" in data.get("answer", ""):
                r.failure("model-loading-message")
            else:
                self.history.append({"question": payload["query"], "answer": data.get("explanation") or data["answer"]})
                r.success()
        self._think()

    @task
    def turn1(self):
        self._ask(1)

    @task
    def turn2(self):
        self._ask(2)

    @task
    def turn3(self):
        self._ask(3)

    @task
    def understood(self):
        self.client.post("/understood", headers=self._auth(), name="POST /understood", json={
            "session_id": self.session_id, "turn": 3, "timestamp": "2025-01-01T00:00:00Z",
            "query": self.thread[2], "answer_snippet": (self.history[-1]["answer"][:120] if self.history else ""),
            "confidence": 0.8, "emotion": "general"})
        self._think()

    @task
    def logout(self):
        self.client.post("/auth/logout", json={"logout_token": self.token, "reason": "explicit"},
                         name="POST /auth/logout")
        self.interrupt()                              # end journey; a new virtual seeker starts next iteration


class Seeker(HttpUser):
    host = os.getenv("LOAD_HOST", "http://localhost:8000")
    wait_time = between(THINK_MIN, THINK_MAX)
    tasks = [SeekerJourney]

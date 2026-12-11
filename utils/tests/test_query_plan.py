"""query_plan: parsing Haiku's reply and falling back (no network)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "backend"))
import query_plan  # noqa: E402
from config import cfg  # noqa: E402


def test_parse_keeps_keywords_and_two_or_more_requests():
    reply = "Sure: " + json.dumps({"keywords": ["Nagasundaram", "Niranjanananda Swami", 5, ""],
                                   "requests": ["Who was Bhagavan's younger brother?", "Was Nagasundaram married?"]})
    p = query_plan.parse(reply, "Who was his brother and was he married?")
    assert p["keywords"] == ["Nagasundaram", "Niranjanananda Swami"]
    assert len(p["requests"]) == 2


def test_parse_one_request_or_the_question_itself_is_no_split():
    q = "What is the nature of the mind?"
    assert query_plan.parse(json.dumps({"keywords": ["mind"], "requests": [q]}), q)["requests"] == []
    assert query_plan.parse(json.dumps({"keywords": [], "requests": ["Only one new request here"]}), q)["requests"] == []


def test_parse_caps_requests_at_three():
    reqs = [f"What did Bhagavan say about topic number {i}?" for i in range(6)]
    assert len(query_plan.parse(json.dumps({"keywords": [], "requests": reqs}), "q")["requests"]) == cfg.query_plan_max_requests == 3


def test_parse_garbage_is_none():
    assert query_plan.parse("no json here", "q") is None
    assert query_plan.parse("{broken", "q") is None


def test_plan_falls_back_to_none(monkeypatch):
    monkeypatch.setattr(cfg, "llm_provider", "claude"); monkeypatch.setattr(cfg, "anthropic_api_key", "")
    assert query_plan.plan("anything") is None            # no key
    monkeypatch.setattr(cfg, "anthropic_api_key", "k")
    monkeypatch.setattr(query_plan, "_ask", lambda *a: (_ for _ in ()).throw(TimeoutError()))
    assert query_plan.plan("anything") is None            # error / timeout

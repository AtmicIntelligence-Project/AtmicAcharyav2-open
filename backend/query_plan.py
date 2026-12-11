"""Query plan: Claude Haiku reads the question before the keyword filter and names (1) the keywords it is about, by the
names the books use, and (2) when the question asks several different things, up to cfg.query_plan_max_requests
self-contained requests to retrieve separately. retriever.retrieve_v2 appends the keywords to the keyword query (the
lexicon maps them to canonical keywords and their aliases) and retrieves each request on its own.

None - no plan - without Claude, an API key, or on any error / timeout / unusable answer: retrieval then runs on the
lexicon match of the question and the rule-based retriever.sub_requests, as before."""
from __future__ import annotations

import json
import logging
import re
from typing import Dict, List, Optional

from config import cfg

logger = logging.getLogger(__name__)
_client = None

_SYSTEM = """A seeker asked a question about Sri Ramana Maharshi (Bhagavan). Plan the search of the books about him.
Reply with JSON only: {"query": "...", "keywords": [...], "requests": [...]}
- query: on a follow-up (an earlier conversation is shown), the question rewritten to stand alone: pronouns and "that" resolved
  from the conversation, the topic it continues named. Otherwise the question unchanged.
- keywords: up to 8 short search terms the books themselves would use for what the question is about: people (with the
  names and spellings the books use: "his younger brother" -> "Nagasundaram", "Niranjanananda Swami"), places, works,
  events, practices and terms. Resolve "he", "his" and "that" from the earlier questions. Not generic words, not Bhagavan's
  own name unless the question is only about him.
- requests: [] when the question asks one thing (also when it merely has several words or parts of one topic). Only when
  it asks clearly different things, up to 3 requests, each a complete question that can be searched on its own (name the
  person or subject; no pronouns), in the seeker's own terms. Do not add a request the seeker did not ask."""


def _ask(question: str, history: List[Dict]) -> str:
    global _client
    import anthropic
    if _client is None:
        _client = anthropic.Anthropic(api_key=cfg.anthropic_api_key, timeout=cfg.query_plan_timeout_s, max_retries=0)
    ctx = "".join(f"Earlier question: {h.get('question', '')}\nEarlier answer: {h.get('answer', '')[:600]}\n" for h in history)
    r = _client.messages.create(model=cfg.claude_model, max_tokens=300, system=_SYSTEM,
                                messages=[{"role": "user", "content": f"{ctx}Question: {question}"}])
    return "".join(b.text for b in r.content if b.type == "text")


def parse(text: str, question: str) -> Optional[Dict[str, List[str]]]:
    """{"keywords": [...], "requests": [...]} from the model's reply, cleaned; None if there is no JSON object."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None
    clean = lambda xs, n, lo, hi: [s.strip() for s in xs if isinstance(s, str) and lo <= len(s.split()) <= hi and len(s) <= 200][:n] \
        if isinstance(xs, list) else []
    keywords = clean(d.get("keywords"), 8, 1, 6)
    asked = question.strip().lower()
    requests = [r for r in clean(d.get("requests"), cfg.query_plan_max_requests, 3, 40) if r.lower() != asked]
    query = d.get("query") if isinstance(d.get("query"), str) and 1 <= len(d["query"].split()) <= 60 else ""
    return {"query": query.strip(), "keywords": keywords, "requests": requests if len(requests) >= 2 else []}   # one request is the question itself


def plan(question: str, history: Optional[List[Dict]] = None) -> Optional[Dict[str, List[str]]]:
    if cfg.llm_provider != "claude" or not cfg.query_plan or not cfg.anthropic_api_key:
        return None
    try:
        p = parse(_ask(question, (history or [])[-cfg.ledger_max_turns:]), question)
    except Exception as e:  # noqa: BLE001 - the plan is optional: never fail retrieval for it
        logger.warning("query plan failed: %s", e)
        return None
    logger.info("query plan: %s", p)
    return p

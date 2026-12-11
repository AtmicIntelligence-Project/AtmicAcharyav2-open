"""
expansion.py — gazetteer-based query expansion (BM25, and the keyword filter via aliases()).

data/gazetteer.json holds groups of names used interchangeably (Sanskrit /
Tamil / English terms, composition titles). If the query names any member of
a group, the other members are appended so BM25 can hit the corpus spelling.
Dense retrieval is untouched. Examples: "Nan Yar" -> "Who Am I",
"Ulladu Narpadu" -> "Reality in Forty Verses", "Jnana" -> "Self-realisation".
"""

from __future__ import annotations

import json
import os
import re
import unicodedata

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "gazetteer.json")
_groups: list[list[str]] | None = None
_names: list[list[str]] | None = None


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return " " + re.sub(r"[^a-z0-9]+", " ", s).strip() + " "


def _load() -> list[list[str]]:
    """Name groups and life events ("farewell note" = "in search of my Father"; a year): what expands a query."""
    global _groups, _names
    if _groups is None:
        with open(_PATH, encoding="utf-8") as f:
            gaz = json.load(f)
        _names = gaz["groups"]
        _groups = _names + gaz.get("events", [])
    return _groups


def groups_in(text: str) -> list[list[str]]:
    """Gazetteer groups (the names one person / place / work goes by) that text mentions."""
    _load()
    nt = _norm(text)
    return [g for g in _names if any(_norm(n) in nt for n in g)]   # not events: the reranker sees names, not phrases


def events_in(text: str) -> list[str]:
    """The life events text mentions, by their first name ("Jayanti", "Mahanirvana"); not the bare years."""
    _load()
    nt = _norm(text)
    return [g[0] for g in _groups[len(_names):] if len(g) > 1 and any(_norm(n) in nt for n in g)]


def expand(query: str) -> str:
    """Return query plus the other names of every gazetteer group it mentions."""
    nq = _norm(query)
    seen = set(nq.split())
    extra: list[str] = []
    for group in _load():
        if any(_norm(n) in nq for n in group):
            # BM25 is bag-of-words: add each new word once so a long alias
            # group doesn't repeat "ramana"/"ashram" and swamp the query.
            for w in " ".join(group).split():
                if _norm(w).strip() not in seen:
                    seen.add(_norm(w).strip())
                    extra.append(w)
    return f"{query} {' '.join(extra)}" if extra else query


def aliases(query: str) -> str:
    """Every name (whole, in order) of every gazetteer group or event the query mentions, the query's own included:
    appended to the keyword query so the keyword filter sees each alias ("Nan Yar" -> "Who Am I", "Self-Enquiry")."""
    nq = _norm(query)
    names = [n for g in _load() if any(_norm(n) in nq for n in g) for n in g]
    return ". ".join(dict.fromkeys(names))


def alias_query(query: str, max_chars: int = 300) -> str:
    """The query with the other names of what it mentions spelled out, for a second search and cross-encoder
    comparison: "What is Nan Yar?" -> "What is Nan Yar? (also called: Who Am I; Self-Enquiry; ...)". "" when the
    gazetteer knows nothing in it."""
    a = aliases(query)
    return f"{query} (also called: {a.replace('. ', '; ')})"[:max_chars] if a else ""

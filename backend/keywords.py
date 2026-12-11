"""
keywords.py — the specific words a chunk or a question is about (data/keywords.json, utils/scripts/build_keywords.py).

Tier 1 specific (people, deities, events, years, rare practices: Suri Nagamma, 1949, pranayama, OM), tier 2
compositions and Ashram buildings / places (Upadesa Saram, Old Hall, Skandasramam), tier 3 general teaching words
(Who am I, Self, mind, heart, Guru), tier 4 other proper nouns, non-English words, dates and events found in the
chunks (Brunton, sphurana, 1896-09-01, Golden Jubilee). Every Layer-1 / Layer-2 record carries its keywords in a
`keywords` field. References are keywords too: "Talk 169", "Letter 154", and a work's verse / question
("Upadesa Undiyar v5", "Nan Yar q10": a composition name with "verse / stanza / question N").
A question's keys come in levels, most specific first: its references, then its tier 1, 2 and 4 keywords, else its
tier 3 ones. Each retrieval pool takes the first level it holds (pool_keys) and only the chunks sharing a key of
that level as its base (matched_first), then scores as before. So "verse 5 of Upadesa Saram" is verse 5 of that work,
or the whole work in a pool without verse 5 - never every verse 5.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Optional

import numpy as np

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "keywords.json")
_YEAR = re.compile(r"\b1[89]\d\d\b")
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATES = (   # (pattern, groups -> (year, month, day)); day None = month and year only
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON},?\s+(1[89]\d\d)\b"), lambda g: (g[2], g[1], g[0])),
    (re.compile(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(1[89]\d\d)\b"), lambda g: (g[2], g[0], g[1])),
    (re.compile(r"\b(\d{1,2})[-./](\d{1,2})[-./](1[89]\d\d|\d\d)\b"), lambda g: (g[2], g[1], g[0])),   # 16-2-46 (Day by Day)
    (re.compile(rf"\b{_MON}\s+(1[89]\d\d)\b"), lambda g: (g[1], g[0], None)),
)
_DATE_KEY = re.compile(r"1[89]\d\d-\d\d(?:-\d\d)?")
_NO = r"\s*(?:no\.?|number|#)?\s*"
_TALK = re.compile(rf"\btalks?{_NO}(\d{{1,3}})\b", re.I)
_LETTER = re.compile(rf"\bletters?{_NO}(\d{{1,3}})\b", re.I)
_UNIT = re.compile(rf"\b(verses?|stanzas?|slokas?|questions?){_NO}(\d{{1,4}})(?:\s*(?:-|to|and|&)\s*(\d{{1,4}}))?", re.I)
_REF_KEY = re.compile(r"(?:Talk|Letter) \d+|.+ [vq]\d+|1[89]\d\d-\d\d-\d\d")   # a full date is an exact reference too
_CLAUSE = re.compile(r"[.;!?\n]+\s")   # not ":" - it joins a label to its text ("Upadesa Saram: Verse 1: Action ...")
_terms: Optional[dict] = None   # folded surface form -> [canonical, tier]
_tier: dict = {}                # canonical -> tier
_re: Optional[re.Pattern] = None
_works: set = set()             # compositions and source books: the keywords a verse / question number belongs to
_books: set = set()             # dated / numbered source books (Talks, Letters, Day by Day): scope pins, never filter
_groups: dict = {}              # group keyword -> its member keywords ("Bhagavan's brothers" -> Nagaswami, Chinnaswami)


def fold(t: str) -> str:
    """Lower case, diacritics folded, hyphens and punctuation as spaces: "Self-Enquiry" -> "self enquiry"."""
    t = "".join(c for c in unicodedata.normalize("NFKD", t.lower()) if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", t))


def load(terms: Optional[dict] = None, works: Optional[list] = None, books: Optional[list] = None,
         groups: Optional[dict] = None) -> None:
    global _terms, _re
    if terms is None:
        data = json.load(open(_PATH, encoding="utf-8")) if os.path.exists(_PATH) else {}
        terms, works, books, groups = data.get("terms", {}), data.get("works", []), data.get("books", []), data.get("groups", {})
    _groups.clear()
    _groups.update(groups or {})
    _works.clear()
    _works.update(works or [])
    _books.clear()
    _books.update(books or [])
    _terms = terms
    _tier.clear()
    _tier.update({c: t for c, t in terms.values()})
    forms = sorted(terms, key=len, reverse=True)   # longest first: "self enquiry" before "self"
    _re = re.compile(r"\b(?:" + "|".join(map(re.escape, forms)) + r")\b") if forms else None


def dates(text: str) -> list[str]:
    """Dates in `text` as "1896-09-01" / "1896-09", however written: "1st September 1896", "September 1, 1896",
    "1-9-1896", "16-2-46" (two-digit years are 19xx). A day already read as a full date is not read again as month-year."""
    t, out = text.lower(), []
    for pat, ymd in _DATES:
        for m in pat.finditer(t):
            y, mo, d = ymd(m.groups())
            mo = _MONTHS.index(mo[:3]) + 1 if not mo.isdigit() else int(mo)
            y = int(y) if len(y) == 4 else 1900 + int(y)
            if 1 <= mo <= 12 and (d is None or 1 <= int(d) <= 31):
                out.append(f"{y}-{mo:02d}" + (f"-{int(d):02d}" if d else ""))
        t = pat.sub(" ", t)
    return out


def references(text: str, found: list[str] = ()) -> list[str]:
    """"Talk 169", "Letter 154", and "<work> v5" / "<work> q10" for each work (composition or source book) named in
    the same clause as a verse / question number, the most specific one (Ulladu Narpadu Anubandham, not also Ulladu Narpadu);
    a range ("verses 6-7") gives each number. With a number, "Who am I?" is the composition Nan Yar."""
    out = [f"Talk {int(n)}" for n in _TALK.findall(text)] + [f"Letter {int(n)}" for n in _LETTER.findall(text)]
    for clause in _CLAUSE.split(text):   # a work pairs with a number in the same clause only ("Ulladu Narpadu
        units = _UNIT.findall(clause)    # verse 28", "verse 5 of Upadesa Saram"), not anywhere in a commentary
        if not units:
            continue
        cf = fold(clause)
        here = [_terms[m][0] for m in _re.findall(cf)] if _re else []
        works = [k for k in here if k in _works]
        if not works and "who am i" in here and "Nan Yar" in _works:
            works = ["Nan Yar"]
            out.append("Nan Yar")   # the work itself too: the fallback when a pool lacks that question
        works = [w for w in works if not any(w != o and w in o for o in works)]
        for unit, a, b in units:
            u = "q" if unit.lower().startswith("q") else "v"
            for n in range(int(a), min(int(b or a), int(a) + 20) + 1):
                out += [f"{w} {u}{n}" for w in works]
    return out


def extract(text: str) -> list[str]:
    """Distinct canonical keywords in `text`, in order of appearance (years as "1949", dates as "1896-09-01",
    references as "Talk 169" / "Upadesa Undiyar v5")."""
    if _terms is None:
        load()
    t = fold(text)
    found = [_terms[m][0] for m in _re.findall(t)] if _re else []
    return list(dict.fromkeys(found + _YEAR.findall(t) + dates(text) + references(text, found)))


def related(keys: set) -> set:
    """`keys` and, for a group keyword, its members (nested groups too): what a passage may carry to match them."""
    out, todo = set(), list(keys)
    while todo:
        k = todo.pop()
        if k not in out:
            out.add(k)
            todo.extend(_groups.get(k, ()))
    return out


def tier(keyword: str) -> int:
    if _terms is None:
        load()
    if _YEAR.fullmatch(keyword):
        return 1
    if _DATE_KEY.fullmatch(keyword) or _REF_KEY.fullmatch(keyword):
        return 4
    return _tier.get(keyword, 3)


def query_keys(query: str) -> list[set[str]]:
    """The keywords a question filters on, in levels, most specific first: [references, specific (tiers 1, 2, 4)],
    or [general (tier 3)] when it has neither; [] when it has none."""
    ks = [k for k in extract(query) if k not in _books]
    refs = {k for k in ks if _REF_KEY.fullmatch(k)}
    specific = {k for k in ks if tier(k) != 3 and k not in refs}
    return [s for s in (refs, specific) if s] or ([set(ks)] if ks else [])


def has_specific(text: str) -> bool:
    """Whether the text names something specific (a reference, person, work, place, date): a follow-up that does not
    keeps the topic of the earlier turn that did."""
    return any(tier(k) != 3 for k in extract(text) if k not in _books)


def reference_keys(query: str) -> set[str]:
    """The exact references a question names ("Talk 169", "Upadesa Undiyar v5"): their passages are pinned."""
    return {k for k in extract(query) if _REF_KEY.fullmatch(k)}


def works_in(query: str) -> set[str]:
    """The works / source books a question names ("Day by Day with Bhagavan"): pinned passages must be from one."""
    return {k for k in extract(query) if k in _works}


def pin_mask(query: str, chunk_keywords: list) -> list[bool]:
    """Which of these chunks / quotes a question pins: those carrying an exact reference it names, and when it names a
    book ("Day by Day ... 24 November 1945") only that book's - unless none of them is from that book."""
    refs = reference_keys(query)
    if not refs:
        return [False] * len(chunk_keywords)
    hit = [bool(refs.intersection(k)) for k in chunk_keywords]
    books = works_in(query)
    in_book = [h and bool(books.intersection(k)) for h, k in zip(hit, chunk_keywords)]
    return in_book if any(in_book) else hit


def pool_keys(levels: list[set], chunk_keywords) -> set:
    """The first level of keys some chunk of this pool carries (empty: the pool is used whole)."""
    for keys in levels:
        if any(keys.intersection(k) for k in chunk_keywords):
            return keys
    return set()


def matched_first(order: np.ndarray, keys: set, chunk_keywords: list, most_first: bool = False) -> np.ndarray:
    """The retrieval base: the rows of `order` (row indexes, best first) sharing a key, in their order; no filling
    from the rest. All of `order` when there are no keys or no row has one (a pool without that name stays usable).
    `most_first` (Layer 2): rows sharing more of the keys first, in their order among equals - "Was his brother
    married?" wants the passages on both his brothers and marriage before those on one."""
    if not keys:
        return order
    n = np.fromiter((len(keys.intersection(chunk_keywords[i])) for i in order), dtype=int, count=len(order))
    if not n.any():
        return order
    kept, n = order[n > 0], n[n > 0]
    return kept[np.argsort(-n, kind="stable")] if most_first else kept

"""
add_gazetteer_terms.py — the Vedanta terms' spellings and the life events into backend/data/gazetteer.json.

  utils/scripts/glossary_terms.txt     each term with its listed alternates and generated spellings (sh / s, a two-word
                                       term joined: build_keywords.variants); its English synonyms (build_keywords.
                                       GLOSSARY_ENGLISH: "seeker") find the group but are not added; the diet line
                                       is left out. A new term needs two forms.
  utils/scripts/life_event_phrases.txt each line as written (the event's names and the books' phrases for it, or a
                                       year) -> gazetteer "events", rewritten on every run. Events expand a BM25 query
                                       and are keywords, but are not names: the reranker's "Also called" line shows
                                       only "groups" (expansion.groups_in).

A glossary line naming a member of an existing group is merged into it; one naming members of two groups is reported
and skipped. Re-running adds nothing new. Afterwards run build_keywords.py (the keyword table joins on these).

Usage (repo root): python utils/scripts/add_gazetteer_terms.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.join(ROOT, "utils", "scripts")
PATH = os.path.join(ROOT, "backend", "data", "gazetteer.json")
sys.path.insert(0, os.path.join(ROOT, "backend"))
from expansion import _norm  # noqa: E402

spec = importlib.util.spec_from_file_location("build_keywords", os.path.join(HERE, "build_keywords.py"))
bk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bk)


def lines(name: str) -> list[list[str]]:
    rows = (l.split("|") for l in open(os.path.join(HERE, name), encoding="utf-8") if l.strip() and not l.startswith("#"))
    return [[f.strip() for f in r if f.strip()] for r in rows]


def vedanta_groups() -> list[tuple[list[str], set]]:
    """(names, names not to add): each glossary term with its listed and generated spellings (as build_keywords
    spells them: not its English synonyms)."""
    out = []
    for forms in lines("glossary_terms.txt"):
        names = list(dict.fromkeys([*forms, *(v for f in forms if f not in bk.GLOSSARY_ENGLISH
                                               for v in sorted(bk.variants(_norm(f).strip())))]))
        if forms[0] not in bk.GLOSSARY_ENGLISH:   # the diet line is not a Vedanta term
            out.append((names, bk.GLOSSARY_ENGLISH))
    return out


def main() -> None:
    gaz = json.load(open(PATH, encoding="utf-8"))
    groups = gaz["groups"]
    key = lambda s: _norm(s).replace(" ", "")   # "mano nasa" is "manonasa"
    added, new, skipped = 0, 0, []
    for names, english in vedanta_groups():
        hit = {i for i, g in enumerate(groups) for n in names if key(n) in {key(x) for x in g}}
        if len(hit) > 1:
            skipped.append(f"{names[0]}: names span {len(hit)} groups ({'; '.join(groups[i][0] for i in sorted(hit))})")
            continue
        g = groups[hit.pop()] if hit else []
        seen, fresh = {_norm(x) for x in g}, []
        for n in names:   # "mano nasa" and "manonasa" both: a query matches the spelling it uses
            if _norm(n) not in seen and n not in english:
                seen.add(_norm(n))
                fresh.append(n)
        if not g and len(fresh) < 2:
            continue
        if not g:
            groups.append(g)
            new += 1
        g += fresh
        added += len(fresh)
    gaz["events"] = lines("life_event_phrases.txt")
    note = (" Vedanta spellings (utils/scripts/glossary_terms.txt) merged by utils/scripts/add_gazetteer_terms.py;"
            " \"events\": life events and years (utils/scripts/life_event_phrases.txt), for BM25 expansion and keywords,"
            " not shown to the reranker as names.")
    gaz["_doc"] += note if note not in gaz["_doc"] else ""
    with open(PATH + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(gaz, fh, ensure_ascii=False, indent=1)
    os.replace(PATH + ".tmp", PATH)
    print(f"{added} names added, {new} new groups, {len(groups)} groups, {len(gaz['events'])} events")
    for s in skipped:
        print("  skipped:", s)


if __name__ == "__main__":
    main()

"""
gen_phase1_tests.py — retrieval tests generated from the corpus's own labels (phase 1 of the testing plan).

  R6  compositions  for each work with numbered verses / questions in RAG_compositions: its first and last verse
                    and up to 3 more at random, asked by its English and its Tamil / Sanskrit name.
                    Gold: a Layer-2 chunk of that work (keyword) labelled with that verse number.
  R8  sources       Talks (Talk N), Letters from Sri Ramanasramam (Letter N), Day by Day with Bhagavan (a dated
                    entry), sampled. Gold: a chunk whose header names that Talk / Letter / date.
  R11 devotees      every who's who devotee, family member, saint and animal, by name and by an alternative
                    name. Gold: a chunk whose `keywords` names them.
Upadesa Manjari is left out of R6: its question numbers restart in each chapter.

Output: backend/batch/phase1_tests.jsonl  {"tid", "req", "turns", "gold": {...}}
Usage (repo root): python utils/tests/gen_phase1_tests.py [--seed 7]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = os.path.join(ROOT, "backend")
sys.path.insert(0, B)
UNIT = re.compile(r"^(.+?)\s+(verses?|questions?)\s+(\d+)(?:-(\d+))?\b")


def names(title: str) -> list[str]:
    """How a visitor names a work: "The Essence of Instruction (Upadesa Saram)" -> both; commentary notes dropped."""
    title = re.sub(r",\s*trans\..*$|,\s*$", "", title).strip()
    m = re.match(r"(.+?)\s*\(([^)]+)\)", title)
    if not m:
        return [title]
    out, inner = [m.group(1).strip()], m.group(2).strip()
    if not re.search(r"commentary|translations|garland of guru|knowledge of the self", inner, re.I):
        out.append(inner.rstrip("?"))
    return out


def compositions(rnd, chunks) -> list[dict]:
    import keywords
    works = collections.defaultdict(set)   # (title, unit) -> numbers
    for c in chunks:
        if c["id"].startswith("RAG_compositions") and (m := UNIT.match(c.get("bm25_index", ""))):
            if "Upadesa Manjari" not in m.group(1):
                works[(m.group(1), m.group(2).rstrip("s"))].add(int(m.group(3)))
    out = []
    for (title, unit), ns in sorted(works.items()):
        work = [k for k in keywords.extract(title) if keywords.tier(k) == 2]
        work = [k for k in work if not any(k != o and k in o for o in work)]   # Ulladu Narpadu Anubandham, not also Ulladu Narpadu
        ns = sorted(ns)
        pick = sorted({ns[0], ns[-1], *rnd.sample(ns, min(3, len(ns)))})
        for n in pick:
            for name in (x.rstrip("?") for x in names(title)):
                q = (f"What does {unit} {n} of {name} say?" if unit == "verse"
                     else f"What is the answer to question {n} of {name}?")
                out.append({"req": "R6", "turns": [q], "gold": {"type": "verse", "title": title, "work": work, "unit": unit, "n": n}})
    return out


def sources(rnd, chunks) -> list[dict]:
    import keywords
    talks = sorted({int(m.group(1)) for c in chunks if (m := re.search(r"^Talks with Sri Ramana Maharshi, Talk (\d+)\b", c.get("header", "")))})
    letters = sorted({int(m.group(1)) for c in chunks if (m := re.search(r"^Letters from Sri Ramanasramam, Letter (\d+)\b", c.get("header", "")))})
    days = sorted({d for c in chunks if c.get("header", "").startswith("Day by Day with Bhagavan,")
                   for d in keywords.dates(c["header"].split("(")[0]) if len(d) == 10})
    out = []
    for n in rnd.sample(talks, 30):
        out.append({"req": "R8", "turns": [f"What did Bhagavan say in Talk {n}?"], "gold": {"type": "source", "pattern": rf"\bTalk {n}\b", "source": "Talks"}})
    for n in rnd.sample(letters, 15):
        out.append({"req": "R8", "turns": [f"What does Letter {n} of Letters from Sri Ramanasramam say?"],
                    "gold": {"type": "source", "pattern": rf"\bLetter {n}\b", "source": "Letters from Sri Ramanasramam"}})
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    for d in rnd.sample(days, 15):
        y, m, dd = map(int, d.split("-"))
        out.append({"req": "R8", "turns": [f"What happened in Day by Day with Bhagavan on {dd} {months[m - 1]} {y}?"],
                    "gold": {"type": "source", "date": d, "source": "Day by Day with Bhagavan"}})
    return out


def devotees() -> list[dict]:
    out = []
    for e in json.load(open(os.path.join(B, "data", "whos_who.json"), encoding="utf-8"))["entities"]:
        if e["category"] not in ("devotee", "family", "saint", "animal"):
            continue
        gold = {"type": "keyword", "keyword": e["name"], "category": e["category"]}
        out.append({"req": "R11", "turns": [f"Who was {e['name']}?"], "gold": gold})
        alt = next((a for a in e.get("match", []) if a.lower() != e["name"].lower() and len(a) > 3), None)
        if alt:
            out.append({"req": "R11", "turns": [f"Tell me about {alt}."], "gold": gold})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    chunks = []
    for f in ("layer2_biased.jsonl", "layer2_blind.jsonl"):
        for l in open(os.path.join(B, "data", f), encoding="utf-8"):
            r = json.loads(l)
            r.pop("embedding", None)
            chunks.append(r)
    tests = compositions(rnd, chunks) + sources(rnd, chunks) + devotees()
    out = os.path.join(B, "batch", "phase1_tests.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for i, t in enumerate(tests, 1):
            fh.write(json.dumps({"tid": f"P1-{i:04d}", **t}, ensure_ascii=False) + "\n")
    print(f"{len(tests)} tests -> {out}:", dict(collections.Counter(t["req"] for t in tests)))


if __name__ == "__main__":
    main()

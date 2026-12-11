"""
One-off: merge a names spreadsheet (column A = the person / entity, B.. = variations) into
backend/data/gazetteer.json, keeping only names that are safe to expand and to join on.

gazetteer.json feeds BM25 query expansion (expansion.expand) AND the keyword table, which joins every
group sharing a name into one key (chunk_retriever._keyword_table). A generic variation such as
"The bird" would make Peacock, Parrot and Bird one item, so a variation is dropped when it is:
  - an epithet ("The Sage", "The Lord") or has no proper word: a word the corpus mostly writes in
    lowercase ("knowledge", "hill"), or one in GENERIC (capitalised in this corpus but not a name);
  - one of the Master's names (every query is about him; expansion would swamp BM25);
  - in DROP (ambiguous: another person / place shares it) or the row pair is in NOT_SAME;
  - already the original (adds nothing: a query naming it already names the original);
  - named by another row with a different original, or already in a different existing group.
Kept names join the existing group they overlap, else form a new group (2+ names).
Writes data_cache/gazetteer_import_report.tsv (row, name, kept / reason).

Usage: python utils/scripts/import_gazetteer_xlsx.py "original variation.xlsx"
"""
import collections
import json
import os
import re
import sys

import openpyxl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "backend", "data")
sys.path.insert(0, os.path.join(ROOT, "backend"))
from expansion import _norm  # noqa: E402

GENERIC = {"self", "god", "lord", "master", "guru", "grace", "truth", "reality", "absolute", "supreme", "being", "divine",
           "mother", "heart", "bliss", "knowledge", "existence", "consciousness", "sri", "goddess", "holy", "sacred", "hill",
           "town", "festival", "gita", "verses", "gospel", "talks", "hymn", "hymns", "reminiscences", "swami", "i", "ashram",
           "sayings"}
MASTER = {"bhagavan", "ramana", "maharshi", "venkataraman", "ayyar"}
MASTER_ROWS = {"sri ramana maharshi", "bhagavan", "ramana", "venkataraman"}
DROP = {   # ambiguous: shared with someone / something else in the corpus
    "sarvadhikari": "title held by later Ashram presidents too",
    "osborne": "Arthur and Lucia Osborne",
    "mudaliar": "Mudaliar Patti and other Mudaliars",
    "narayana": "devotees named Narayana (Narayana Iyer ...)",
    "virupaksha": "Virupaksha Devar, the saint",
    "festival of siva": "descriptive, not a name (Sivaratri is the festival of Siva)",
    "saivite hymns": "covers Tiruvachakam etc. too",
    "madurai": "expansion test: Madurai queries stay unexpanded",
    "madura": "expansion test: Madurai queries stay unexpanded",
}
NOT_SAME = {frozenset(p) for p in [("arunachala", "tiruvannamalai"), ("virupaksha cave", "skandasramam"),
                                   ("lakshmi", "cow lakshmi"), ("arunachala puranam", "glory of arunachala")]}


def case_stats() -> tuple[collections.Counter, collections.Counter]:
    lower, upper = collections.Counter(), collections.Counter()
    for f in ("layer1.jsonl", "layer2_biased.jsonl", "layer2_blind.jsonl"):
        with open(os.path.join(DATA, f), encoding="utf-8") as fh:
            for line in fh:
                for w in re.findall(r"[A-Za-z]+", json.loads(line)["text"]):
                    (upper if w[0].isupper() else lower)[w.lower()] += 1
    return lower, upper


def main(xlsx: str) -> None:
    lower, upper = case_stats()
    proper = lambda w: w not in GENERIC and w not in MASTER and (lower[w] < 5 or upper[w] > lower[w])
    n = lambda s: _norm(s).strip()
    c = lambda s: n(s).replace(" ", "")   # "Aksharamanamalai" is "Akshara Mana Malai"

    rows = [[str(v).strip() for v in r if v and str(v).strip()] for r in openpyxl.load_workbook(xlsx).active.iter_rows(min_row=2, values_only=True)]
    rows = [r for r in rows if r]
    named_by = collections.defaultdict(set)   # name -> originals of the rows naming it
    for r in rows:
        for x in r:
            named_by[n(x)].add(n(r[0]))

    path = os.path.join(DATA, "gazetteer.json")
    gaz = json.load(open(path, encoding="utf-8"))
    groups = gaz["groups"]
    group_of = lambda x: {i for i, g in enumerate(groups) if c(x) in {c(y) for y in g}}

    report, new = [], 0
    for r in rows:
        orig = n(r[0])
        if orig in MASTER_ROWS:
            report += [(r[0], x, "dropped: the Master's names") for x in r]
            continue
        # rows naming each other ("Forty Verses" <-> "Ulladu Narpadu") are one entity
        mutual = lambda o: o == orig or (orig in named_by[o] and o in named_by[orig] and frozenset((o, orig)) not in NOT_SAME)
        kept = []
        for x in r:
            k = n(x)
            others = {o for o in named_by[k] if not mutual(o)} if x is not r[0] else set()
            reason = ("epithet" if x.lower().startswith("the ") else
                      f"ambiguous: {DROP[k]}" if k in DROP else
                      "different entity" if frozenset((k, orig)) in NOT_SAME else
                      "no proper word" if not any(proper(w) for w in k.split()) else
                      "the original's name inside it" if x is not r[0] and f" {orig} " in f" {k} " else
                      f"also a variation of: {', '.join(sorted(others))}" if others else None)
            report.append((r[0], x, f"dropped: {reason}" if reason else "kept"))
            if not reason and k not in {n(y) for y in kept}:
                kept.append(x)
        hit = set().union(*(group_of(x) for x in kept)) if kept else set()
        if len(hit) > 1:
            report.append((r[0], "", f"not merged: names span {len(hit)} existing groups"))
        elif hit:
            g = groups[hit.pop()]
            add = [x for x in kept if n(x) not in {n(y) for y in g}]
            g += add
            new += len(add)
        elif len({n(x) for x in kept}) >= 2:
            groups.append(kept)
            new += len(kept)

    note = f" Merged from {os.path.basename(xlsx)} by utils/scripts/import_gazetteer_xlsx.py (generic / ambiguous variations dropped)."
    gaz["_doc"] += note if note not in gaz["_doc"] else ""
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(gaz, fh, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)
    out = os.path.join(ROOT, "backend", "data_cache", "gazetteer_import_report.tsv")
    with open(out, "w", encoding="utf-8") as fh:
        fh.writelines("\t".join(t) + "\n" for t in [("row", "name", "result"), *report])
    print(f"{new} names added; {len(groups)} groups; report: {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "original variation.xlsx"))

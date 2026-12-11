"""
audit_glossary.py — check every glossary definition (backend/glossary.py) against the corpus, by source authority.

Source authority (docs/architecture.md): Bhagavan's own words first, then Muruganar and Arthur Osborne, then others.
For each distinct definition:
  mentions   the corpus passages naming the term or an alias, by tier:
               A  Bhagavan's words: Layer-1 quotes (not Muruganar's), Layer-2 chunks flagged `bhagavan`
               B  Muruganar (Guru Vachaka Kovai, his commentary) and Arthur Osborne's books
               C  everyone else (factual summaries are left out: they are curated, not a source)
  support    the closest such passage per tier: cosine of the definition and the passage (AtmicEmbeddingv3)
  claims     years, numbers and proper names (people, places, works: capitalised keywords, spelling variants
             merged) in the definition, each checked against the passages naming the term (their `keywords`
             field and text); a claim no such passage states is listed as unverified. A flag is a lead, not a
             verdict: check it against the books (another spelling or wording can hide the support)
  verdict    Bhagavan / Muruganar-Osborne / others only / weak / not in the corpus (support >= --min-sim)

Output: backend/data_cache/glossary_audit.xlsx (one row per definition, the best passage of each tier shown)
and .jsonl. Usage (repo root): python utils/scripts/audit_glossary.py [--min-sim 0.6]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = os.path.join(ROOT, "backend")
TIER_B = re.compile(r"Muruganar|Guru Vachaka Kovai|Garland of Guru|Osborne|Path of Self-Knowledge|"
                    r"Teachings of Ramana Maharshi in His Own Words", re.I)
NUM = re.compile(r"\b(1[89]\d\d|\d{1,3}(?:,\d{3})+|\d{2,4})\b")   # "2,659" is one number


def tier(layer: str, r: dict) -> str:
    src = " ".join(filter(None, (r.get("header", ""), r.get("bm25_index", ""), r.get("source_reference", ""), r["id"])))
    if TIER_B.search(src):
        return "B"
    if layer == "L1" or r.get("bhagavan"):
        return "A"
    return "C"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-sim", type=float, default=0.6)
    a = ap.parse_args()
    for k, v in (("JWT_SECRET", "unused"), ("HF_API_URL", "http://unused.invalid"), ("HF_API_TOKEN", "unused")):
        os.environ.setdefault(k, v)
    os.chdir(B)
    sys.path.insert(0, B)
    import embedder
    import glossary
    import keywords

    # corpus: text, tier, vector
    recs, vecs = [], []
    l1v = np.load(os.path.join(B, "data_cache", "citation_v3_vecs.npy"))
    for i, l in enumerate(open(os.path.join(B, "data", "layer1.jsonl"), encoding="utf-8")):
        r = json.loads(l)
        r.pop("embedding", None)
        recs.append((r, tier("L1", r), "L1"))
        vecs.append(l1v[i])
    for f in ("layer2_biased.jsonl", "layer2_blind.jsonl"):
        for l in open(os.path.join(B, "data", f), encoding="utf-8"):
            r = json.loads(l)
            if r["id"].startswith("RAG_factual_summaries"):
                continue
            vecs.append(np.asarray(r.pop("embedding"), dtype=np.float32))
            recs.append((r, tier("L2", r), "L2"))
    V = np.asarray(vecs, dtype=np.float32)
    texts = [keywords.fold(r["text"]) for r, _, _ in recs]
    kwsets = [set(r.get("keywords", ())) for r, _, _ in recs]
    print(f"{len(recs)} passages", dict(collections.Counter(t for _, t, _ in recs)), flush=True)

    defs = collections.defaultdict(list)
    for term, d in glossary._GLOSSARY.items():
        defs[d].append(term)
    D = np.asarray(embedder.embed_passages(list(defs)), dtype=np.float32)

    rows = []
    for (d, terms), dv in zip(defs.items(), D):
        forms = sorted({keywords.fold(t) for t in terms if keywords.fold(t)}, key=len, reverse=True)
        rx = re.compile(r"\b(?:" + "|".join(map(re.escape, forms)) + r")\b")
        idx = [i for i, t in enumerate(texts) if rx.search(t)]
        by = collections.defaultdict(list)
        for i in idx:
            by[recs[i][1]].append(i)
        best = {}
        for t, ids in by.items():
            sims = V[ids] @ dv
            j = int(np.argmax(sims))
            r = recs[ids[j]][0]
            best[t] = (round(float(sims[j]), 3), r.get("header") or r.get("source_reference") or r["id"].split("::")[0],
                       " ".join(r["text"].split())[:400])
        # factual claims: years / numbers, and proper names (capitalised canonical keywords) other than the term
        own = {k for t in terms for k in keywords.extract(t)}
        names = {k for k in keywords.extract(d) if k[:1].isupper() and k not in own and not re.fullmatch(r"\S+ [vq]\d+", k)}
        nums = set(NUM.findall(d))
        claims = names | nums
        unverified = sorted([n for n in names if not any(n in kwsets[i] for i in idx)] +   # texts are folded:
                            [n for n in nums if not any(re.search(rf"\b{n.replace(',', ' ?')}\b", texts[i]) for i in idx)])  # "2,659" = "2 659"
        sim = {t: best[t][0] for t in best}
        verdict = ("not in the corpus" if not idx else
                   "Bhagavan" if sim.get("A", 0) >= a.min_sim else
                   "Muruganar / Osborne" if sim.get("B", 0) >= a.min_sim else
                   "others only" if sim.get("C", 0) >= a.min_sim else "weak")
        rows.append({"terms": terms, "definition": d, "mentions": {t: len(by[t]) for t in "ABC"},
                     "best": best, "claims": sorted(claims), "unverified": unverified, "verdict": verdict})

    out = os.path.join(B, "data_cache", "glossary_audit")
    with open(out + ".jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    import openpyxl
    from openpyxl.styles import Alignment, Font
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "audit"
    head = ["terms", "definition", "verdict", "unverified claims", "mentions A/B/C",
            "A sim", "A: Bhagavan's words (best)", "B sim", "B: Muruganar / Osborne (best)", "C sim", "C: others (best)",
            "reviewer: keep / rewrite / remove", "reviewer: new definition"]
    ws.append(head)
    order = {"not in the corpus": 0, "weak": 1, "others only": 2, "Muruganar / Osborne": 3, "Bhagavan": 4}
    for r in sorted(rows, key=lambda r: (order[r["verdict"]], -len(r["unverified"]))):
        cell = lambda t: f"[{r['best'][t][1]}] {r['best'][t][2]}" if t in r["best"] else ""
        ws.append([", ".join(r["terms"]), r["definition"], r["verdict"], ", ".join(r["unverified"]),
                   "/".join(str(r["mentions"][t]) for t in "ABC"),
                   r["best"].get("A", ("",))[0], cell("A"), r["best"].get("B", ("",))[0], cell("B"),
                   r["best"].get("C", ("",))[0], cell("C"), "", ""])
    for c in ws[1]:
        c.font = Font(bold=True)
    for col, w in zip("ABCDEFGHIJKLM", (22, 60, 16, 22, 12, 7, 60, 7, 60, 7, 60, 18, 40)):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"
    wb.save(out + ".xlsx")
    print(f"{len(rows)} definitions -> {out}.xlsx:", dict(collections.Counter(r["verdict"] for r in rows)),
          "| with unverified claims:", sum(bool(r["unverified"]) for r in rows))


if __name__ == "__main__":
    main()

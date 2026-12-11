"""
One-off: keep only the direct words of Bhagavan or Muruganar in data/layer1.jsonl (the displayed quotes).
Removed: facts (copied to Layer 2 by add_layer1_facts.py), editorials / expositions (Mountain Path
Editorial, Maha Yoga), and narration about Bhagavan ("Bhagavan refused a special diet ...",
"He showed that ..."). The `bhagavan` flag alone is not trusted: many unflagged records are his sayings
and a few flagged ones are narration. Rows of data_cache/citation_v3_vecs.npy are dropped to match, so
nothing is re-embedded. Writes docs/layer1_removed.tsv (id, reason, source, text) for review.

Usage: python utils/scripts/clean_layer1.py [--dry-run]
"""
import json
import os
import re
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L1 = os.path.join(ROOT, "backend", "data", "layer1.jsonl")
V3 = os.path.join(ROOT, "backend", "data_cache", "citation_v3_vecs.npy")
REPORT = os.path.join(ROOT, "docs", "layer1_removed.tsv")

MURUGANAR = re.compile(r"Guru Vachaka Kovai|Akshara Mana ?Malai|Sannidhi Murai|Muruganar", re.I)
NOT_HIS_WORDS = re.compile(r"Ashram Fact Sheet|Mountain Path Editorial|^Maha Yoga|Lakshmana Sarma", re.I)
# narration opening with him as the subject: "He taught that ...", "Bhagavan's mother ...", "Once Bhagavan ..."
THIRD = re.compile(r"^(?:Sri |Bhagavan |Then |Once |When |Here |Later,? )*(?:Bhagavan|Maharshi|Ramana|Sri Ramana|Swami|He|His|Him)\b(?:’s|'s)?\s+(?!is\b|am\b|who\b|that\b)", re.I)   # "He who ..." teaches
NARR = re.compile(r"^(?:Sri )?(?:Bhagavan|Maharshi)\s+(?:stated|taught|told|explained|said that|would|was|were|had|did|noted|remarked|"
                  r"emphasi[sz]ed|advised|described|declared|insisted|never|always|used to|recounted|narrated|once|then|also)\b")
NAMED = re.compile(r"\b(?:Sri Bhagavan|Bhagavan|Maharshi|Sri Ramana|Bhagwan)\b")   # he does not call himself "Bhagavan"
TIMELINE = re.compile(r"^[A-Z][\w’' ()-]{2,40}: (?:[A-Z][a-z]+s|He|Mother|Moves|Arrives|Leaves)\b")
QUOTED = re.compile(r"[\"“”]|\b(?:said|says|replied|answered|asked|told me|told us|told him|told her)\s*[,:]")


def label(text: str) -> str:
    m = re.match(r"^([^:]{3,140}):\s", text)
    return m[1] if m else ""


def body(text: str) -> str:
    """Text without its "Talks with ..., Talk 189: " label and without quote marks wrapping the whole of it
    ('"Bhagavan would get up ..."' is narration in quote marks, not his words)."""
    b = re.sub(r"^[^:]{3,140}:\s", "", text, count=1).strip()
    if b[:1] in "\"“" and len(re.findall(r"[\"“”]", b[1:])) <= 1:   # one opening mark, at most a closing one
        b = b.strip("\"“” .")
    return b


def unquote(text: str) -> str:
    return re.sub(r"[\"“][^\"”]*[\"”]", " ", text)


def reason(r: dict) -> str:
    """'' to keep, else why the record is not his (or Muruganar's) direct words."""
    ref, b = r.get("source_reference", ""), body(r["text"])
    if re.match(r"Fact \d+", r.get("bm25_index", "")) or "Fact Sheet" in ref:
        return "fact (in Layer 2)"
    if MURUGANAR.search(ref + " " + label(r["text"])):   # his works, not "a devotee went to Muruganar ..."
        return ""
    if NOT_HIS_WORDS.search(ref):
        return "editorial / exposition"
    if r.get("bhagavan"):   # flagged his words: drop only narration about him
        return "narration about him" if NARR.match(b) and not QUOTED.search(b) else ""
    if THIRD.match(b) and not QUOTED.search(b):
        return "third-person observation"
    if NAMED.search(unquote(b)):   # devotees' anecdotes, even with his words inside
        return "names him in the third person"
    if TIMELINE.match(b):
        return "timeline line"
    return ""


def main() -> None:
    # Always from the original (first backup), so a re-run with changed rules is repeatable and the
    # report lists every removal.
    src_l1, src_v3 = (p + ".pre_cleanup" if os.path.exists(p + ".pre_cleanup") else p for p in (L1, V3))
    recs = [json.loads(l) for l in open(src_l1, encoding="utf-8")]
    vecs = np.load(src_v3)
    assert len(vecs) == len(recs), f"{src_v3} has {len(vecs)} rows, {src_l1} {len(recs)}: rebuild it first"
    why = [reason(r) for r in recs]
    keep = [i for i, w in enumerate(why) if not w]
    counts = {}
    for w in why:
        if w:
            counts[w] = counts.get(w, 0) + 1
    print(f"keep {len(keep)}, remove {len(recs) - len(keep)}: {counts}")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("id\treason\tsource_reference\ttext\n")
        for r, w in zip(recs, why):
            if w:
                fh.write("\t".join([str(r["id"]), w, r.get("source_reference", ""), " ".join(r["text"].split())]) + "\n")
    print(f"wrote {REPORT}")
    if "--dry-run" in sys.argv:
        return
    for path in (L1, V3):   # the first run's backup is the original; never overwritten
        if not os.path.exists(path + ".pre_cleanup"):
            shutil.copy2(path, path + ".pre_cleanup")
    tmp = L1 + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for i in keep:
            fh.write(json.dumps(recs[i], ensure_ascii=False) + "\n")
    os.replace(tmp, L1)
    np.save(V3, vecs[keep])
    print(f"wrote {L1} and {V3}: {len(keep)} quotes")


if __name__ == "__main__":
    main()

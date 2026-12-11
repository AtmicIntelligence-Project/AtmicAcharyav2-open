"""
One-off generator for backend/domain_dictionary.txt (SymSpell "term count" lines).

Reads the `text` of the Production chunk files (layer1 / layer2_* / dialogues_rechunked)
plus the single-word keys of glossary.py. No POS tagger: nltk/spaCy are not in
requirements.txt, so this uses a light heuristic:
  keep a token (len>=4, freq>=MIN_FREQ) if it is
    - a proper noun: capitalised in >=80% of its non-sentence-initial occurrences, or
    - not in symspellpy's English dictionary (Sanskrit/Tamil transliterations), or
    - a glossary key.
  Common English nouns are skipped: the runtime English SymSpell dictionary already covers them.
ponytail: capitalisation heuristic misses rare lowercase common-noun jargon; add spaCy if needed.

Usage: python utils/scripts/build_domain_dictionary.py [production_dir]
"""
from __future__ import annotations

import collections
import glob
import json
import os
import re
import sys

_BACKEND = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "backend")  # scripts live in utils/scripts
sys.path.insert(0, _BACKEND)
_DEFAULT_DIR = os.path.join(os.path.dirname(_BACKEND), "..", "AtmicAcharyav1-main", "upgrades", "Production")
_OUT = os.path.join(_BACKEND, "domain_dictionary.txt")
_TOKEN = re.compile(r"[A-Za-z][A-Za-z'-]*")
_MIN_LEN, _MIN_FREQ = 4, 5


def _texts(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "text" in r:
                yield r["text"]
            for c in r.get("chunks", []):  # dialogues_rechunked nests chunks
                yield c.get("text", "")


def build(texts, glossary_terms, english: set[str]) -> list[tuple[str, int]]:
    freq, caps, non_initial = collections.Counter(), collections.Counter(), collections.Counter()
    for t in texts:
        for m in _TOKEN.finditer(t):
            w = m.group().strip("'-")
            if len(w) < _MIN_LEN:
                continue
            k = w.lower()
            freq[k] += 1
            before = t[: m.start()].rstrip()
            if before and before[-1] not in ".?!:\"'“‘”":  # not sentence-initial
                non_initial[k] += 1
                caps[k] += w[0].isupper()
    out = {}
    for k, n in freq.items():
        proper = non_initial[k] > 0 and caps[k] / non_initial[k] >= 0.8
        if n >= _MIN_FREQ and (proper or k not in english):
            out[k] = n
    for g in glossary_terms:
        if " " not in g and _TOKEN.fullmatch(g):
            out[g] = max(out.get(g, 0), freq.get(g, 0), 1)
    return sorted(out.items(), key=lambda kv: -kv[1])


def main() -> None:
    import symspellpy
    import glossary

    d = sys.argv[1] if len(sys.argv) > 1 else _DEFAULT_DIR
    files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
    if not files:
        raise SystemExit(f"No .jsonl in {d}")
    with open(os.path.join(os.path.dirname(symspellpy.__file__), "frequency_dictionary_en_82_765.txt"), encoding="utf-8") as f:
        english = {l.split()[0] for l in f if l.strip()}
    rows = build((t for p in files for t in _texts(p)), glossary._GLOSSARY.keys(), english)
    with open(_OUT, "w", encoding="utf-8") as f:
        f.writelines(f"{k} {n}\n" for k, n in rows)
    print(f"{len(files)} files -> {len(rows)} terms -> {_OUT}")


if __name__ == "__main__":
    main()

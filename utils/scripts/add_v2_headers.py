"""
One-off: add a `header` (book, chapter, narrator / author) to the RAG_gold_v2 / RAG_factual_v2 chunks
in data/layer2_biased.jsonl and data/layer2_blind.jsonl, so source chips and the prompt name the book
instead of the file. `text` and `embedding` are untouched, so nothing is re-embedded. Re-runnable.

Book, first that applies:
  1. meta   the FinalRetriever v2 source record: verification.source_pdf, topic slug ("talks::Talk 164",
            "gvk::v766"), or the citation ("Metadata: Chapter 24: ...; Book: Ramana Leela").
            source_books is not used: on curated chunks it names the book the chunk is ABOUT.
  2. quote  a quoted sentence (40+ chars) found verbatim in exactly one book's headed chunks
            (the other Layer-2 pools, headed by add_layer2_headers.py) -> that chunk's header.
  3. nn     the nearest headed chunk by embedding, cosine >= NN_MIN -> its header.
A meta book without a chapter takes its nearest same-book chunk's header when that clears NN_MIN.
Also writes `about`: the person the source record's locus names ("Works: He authored Guru Ramana ..." is
about S. S. Cohen) when the text itself doesn't name them; chunk_retriever shows it as "About: <name>".
Calibrated on the 1,312 chunks with a verified source PDF: quote 45/45 correct; NN_MIN 0.85 -> 95%
book precision. No match: no header (chunk_retriever labels the chip as a curated summary).
Writes data_cache/v2_headers_review.csv (id, method, score, header) for spot checks.

Usage: python utils/scripts/add_v2_headers.py [FinalRetriever/layer2 dir]
"""
import ast
import bisect
import collections
import csv
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from add_layer2_headers import B, BOOKS, header  # noqa: E402
import glossary  # noqa: E402
from prompt_builder import _RAMANA  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else "/Users/yashasvialladi/Documents/SriRamana/FinalRetriever/layer2"
V2 = ("RAG_gold_v2.jsonl", "RAG_factual_v2.jsonl")
REF_POOLS = {"RAG_dialogues.jsonl", "RAG_misc.jsonl", "RAG_bio.jsonl", "RAG_devotees.jsonl", "RAG_animals_and_birds.jsonl",
             "RAG_core_teachings.jsonl", "RAG_arunachala.jsonl", "RAG_compositions.jsonl"}
NN_MIN = 0.85  # ponytail: one global cutoff; raise it if reviewers find wrong books on nn rows

BOOKS.update({   # in place: header() reads this dict
    "Guru Vachaka Kovai": ("Guru Vachaka Kovai", f"{_RAMANA}'s sayings recorded in Tamil verse by Muruganar"),
    "The Mountain Path": ("The Mountain Path", "editorial, Sri Ramanasramam journal"),
    "Akshara Manamalai": ("Arunachala Akshara Mana Malai", f"hymn composed by {_RAMANA}, with commentary"),
    "Anuvada Noonmalai": ("Anuvada Noonmalai", None),
})
# Any spelling of a book (source_pdf, slug, citation) -> BOOKS key; the earliest match in the string wins,
# so "Self-Realisation & Sri Ramana Leela" is Self-Realisation.
_ALIASES = [(re.compile(p, re.I), k) for p, k in [
    (r"\btalks?\b", "Talks with Sri Ramana Maharshi"),
    (r"guru.vachaka|^gvk", "Guru Vachaka Kovai"),
    (r"own.words", "The Teachings of Ramana Maharshi in His Own Words"),
    (r"gospel", "Maharshi's Gospel"),
    (r"collected.works|devikalottara|atma bodha", "The Collected Works of Ramana Maharshi"),
    (r"words.of.grace", "Words of Grace"),
    (r"letters from|^letters", "Letters from Sri Ramanasramam"),
    (r"\bgems", "Gems from Bhagavan"),
    (r"path.(of.)?self", "Ramana Maharshi and the Path of Self-Knowledge"),
    (r"maha.?yoga", "Maha Yoga, or The Upanishadic Lore in the Light of the Teachings of Bhagavan Sri Ramana"),
    (r"day.?by.?day", "Day by Day with Bhagavan"),
    (r"reminiscences|^gvs", "Sri Ramana Reminiscences (G.V. Subbaramayya)"),
    (r"cherished", "Cherished Memories (T.R. Kanakammal)"),
    (r"feet.of.bhagavan", "At the Feet of Bhagavan (T.K. Sundaresa Iyer)"),
    (r"guru.?ramana", "Guru Ramana: Memories and Notes"),
    (r"self.reali[sz]", "Self-Realisation: Life and Teachings of Sri Ramana Maharshi"),
    (r"living.with", "Living with the Master (Kunjuswami's Reminiscences)"),
    (r"leela", "Sri Ramana Leela"),
    (r"mountain.path", "The Mountain Path"),
    (r"akshara", "Akshara Manamalai"),
    (r"anuvada", "Anuvada Noonmalai"),
]]
_LOCUS = re.compile(r"\b(Talk|Verse|Letter|Chapter|Entry)\s*:?\s*[\w.\-]+")


def _lit(v):
    """v2 records hold some fields as Python-literal strings ("{'source_pdf': ...}")."""
    return ast.literal_eval(v) if isinstance(v, str) and v[:1] in "[{" else (v or None)


def book_of(s: str) -> str | None:
    hits = [(m.start(), k) for p, k in _ALIASES if (m := p.search(s or ""))]
    return min(hits)[1] if hits else None


def from_citation(cit: str) -> tuple[str | None, str]:
    """("Metadata: Chapter 24: Harassment by Sadhus; Book: Ramana Leela") -> (Sri Ramana Leela, Chapter 24: ...)."""
    parts = [p.strip() for p in cit.replace("Metadata:", "").split(";") if p.strip()]
    book_part = next((p for p in parts if p.startswith("Book:")), None)
    if book_part is None:   # "Letters from Sri Ramanasramam, Letter 151" / "Guru Vachaka Kovai; Verse 35"
        m = re.match(r"([^,;]*)[,;]?(.*)", cit)
        book_part, rest = m[1], [m[2].strip()]
    else:
        rest = [p for p in parts if p is not book_part]
    chapter = next((re.sub(r"^(Letter|Talk|Verse):\s*", r"\1 ", re.sub(r"^(Chapter/Section|Chapter|Entry):\s*", "", p)) for p in rest if p), "")
    if not chapter and (m := _LOCUS.search(book_part)):   # "Book: Guru Vachaka Kovai (Verse 828)"
        chapter = m[0]
    return book_of(book_part), chapter.rstrip(".")


def from_meta(s: dict) -> tuple[str | None, str]:
    topic = str(s.get("topic") or "")
    slug, _, rest = topic.partition("::")
    chapter = ""
    if slug == "talks" and rest.startswith("Talk"):
        chapter = rest
    elif slug == "gvk" and rest.startswith("v"):
        chapter = f"Verse {rest[1:]}"
    if v := _lit(s.get("verification")):
        return book_of(v["source_pdf"]), chapter
    if rest and (b := book_of(slug)):
        return b, chapter
    return from_citation(s.get("citation") or "")


def main() -> None:
    src = {}
    for f in V2:
        with open(os.path.join(SRC, f), encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                src[f"{f}::{r['id']}"] = r

    files = {c: [json.loads(l) for l in open(os.path.join(B, "data", c), encoding="utf-8")]
             for c in ("layer2_biased.jsonl", "layer2_blind.jsonl")}
    rows = [r for rs in files.values() for r in rs]
    ref = [r for r in rows if r["id"].split("::")[0] in REF_POOLS and r.get("header")]
    v2 = [r for r in rows if r["id"].split("::")[0] in V2]
    unit = lambda rs: (lambda m: m / np.linalg.norm(m, axis=1, keepdims=True))(np.array([r["embedding"] for r in rs], dtype=np.float32))
    sims = unit(v2) @ unit(ref).T
    top = np.argsort(-sims, axis=1)[:, :5]

    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    starts, pos, parts = [], 0, []
    for r in ref:
        starts.append(pos)
        parts.append(f" {norm(r['text'])} |")
        pos += len(parts[-1])
    big = "".join(parts)
    title = lambda h: re.split(r",| \(", h)[0].strip()

    def by_quote(text: str) -> str | None:
        """Header of a chunk holding the text's quotes, when they all point at one book."""
        books = collections.defaultdict(list)
        for q in re.findall(r"[“\"]([^”\"]{40,})[”\"]", text):
            q = " ".join(norm(q).split()[:25])
            i = big.find(q) if len(q) >= 40 else -1
            while i != -1:
                h = ref[bisect.bisect_right(starts, i) - 1]["header"]
                books[title(h)].append(h)
                i = big.find(q, i + 1)
        return next(iter(books.values()))[0] if len(books) == 1 else None

    report, n = [], collections.Counter()
    for i, r in enumerate(v2):
        s = src.get(r["id"])
        book, chapter = from_meta(s) if s else (None, "")
        near = [(float(sims[i, j]), ref[j]["header"]) for j in top[i] if sims[i, j] >= NN_MIN]
        if book in BOOKS:
            same = [h for _, h in near if h.startswith(BOOKS[book][0])]
            h, method = (same[0], "meta+nn") if not chapter and same else (header(book, chapter), "meta")
        elif h := by_quote(r["text"]):
            method = "quote"
        elif near:
            h, method = near[0][1], "nn"
        else:
            h, method = None, "none"
        if h:
            r["header"] = h
        else:
            r.pop("header", None)
        loc = glossary.people_in(s.get("locus") or "") if s else []
        if len(loc) == 1 and loc[0] not in glossary.people_in(r["text"]):
            r["about"] = loc[0]
            n["about"] += 1
        else:
            r.pop("about", None)
        n[method] += 1
        report.append((r["id"], method, round(float(sims[i, top[i, 0]]), 3), h or ""))

    for c, rs in files.items():
        path = os.path.join(B, "data", c)
        with open(path + ".tmp", "w", encoding="utf-8") as fh:
            for r in rs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(path + ".tmp", path)
    with open(os.path.join(B, "data_cache", "v2_headers_review.csv"), "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([("id", "method", "top_cosine", "header"), *report])
    print(f"{len(v2)} v2 chunks: {dict(n)}")


if __name__ == "__main__":
    main()

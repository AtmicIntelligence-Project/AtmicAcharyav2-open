"""
One-off: build data/topic_map.json, the passages an acharya would cite for each teaching topic, from
Arthur Osborne's "The Teachings of Ramana Maharshi in His Own Words".

Topics are the book's chapters and sub-headings (fonts: chapter BakerSignet-SC700 20pt, sub-heading
BakerSignet 16pt; a chapter with no sub-headings is one topic). A topic's key passages are the Layer-2
chunks that share MIN_SHARED 8-word runs with Osborne's text under that heading: his own chunks
(RAG_core_teachings) and the originals he quotes (Talks, Day by Day, Gospel, Who Am I?, ...).
chunk_retriever matches a teaching question to its topics and brings these passages forward.
Writes data_cache/topic_map_review.tsv (topic, chunk id, shared runs, header) for spot checks. Re-runnable.

Usage: python utils/scripts/build_topic_map.py [path to 1062_Teachings_In_His_Own_Words_Osborne.pdf]
"""
import collections
import json
import os
import re
import sys

import fitz

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "backend", "data")
PDF = sys.argv[1] if len(sys.argv) > 1 else "/Users/yashasvialladi/Documents/SriRamana/RAG_chunks/pdfs/1062_Teachings_In_His_Own_Words_Osborne.pdf"
FIRST, LAST = 10, 214   # chapter One .. end of The Goal (front matter and index skipped)
N = 8                   # words per run
MIN_SHARED = 4          # ~11 consecutive words in common: a quotation, not a shared phrase


def runs(text: str) -> set:
    w = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()
    return {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}


def sections() -> list[dict]:
    """[{chapter, section, pages, text}] in book order."""
    out, chapter, doc = [], None, fitz.open(PDF)
    for i in range(FIRST, LAST):
        for b in doc[i].get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                text = "".join(s["text"] for s in spans).strip()
                if not spans:
                    continue
                font, size = spans[0]["font"], round(spans[0]["size"])
                if font.startswith("BakerSignet-SC") and size == 20:          # chapter title
                    chapter = text.title()
                    out.append({"chapter": chapter, "section": "", "pages": [i, i], "text": ""})
                elif font.startswith("BakerSignet") and size == 16:          # sub-heading (may wrap)
                    last = out[-1]
                    if last["section"] and not last["text"].strip():
                        last["section"] += " " + text.title()
                    else:
                        out.append({"chapter": chapter, "section": text.title(), "pages": [i, i], "text": ""})
                elif size >= 11 and out:                                      # body; 10pt = headers, footnotes
                    out[-1]["text"] += " " + text
                    out[-1]["pages"][1] = i
    return [s for s in out if len(s["text"].split()) > 50]


def main() -> None:
    secs = sections()
    chunks = [json.loads(l) for f in ("layer2_biased.jsonl", "layer2_blind.jsonl")
              for l in open(os.path.join(DATA, f), encoding="utf-8")]
    owner = collections.defaultdict(set)   # run -> sections holding it
    for k, s in enumerate(secs):
        for r in runs(s["text"]):
            owner[r].add(k)
    topics = [{"topic": f"{s['chapter']} › {s['section']}" if s["section"] else s["chapter"],
               "chapter": s["chapter"], "section": s["section"], "pdf_pages": s["pages"], "chunks": []} for s in secs]
    review = []
    for c in chunks:
        shared = collections.Counter(k for r in runs(c["text"]) for k in owner.get(r, ()))
        for k, n in shared.items():
            if n >= MIN_SHARED:
                topics[k]["chunks"].append(c["id"])
                review.append((topics[k]["topic"], c["id"], str(n), c.get("header", "")))
    note = ("Teaching topics = chapters / sub-headings of Arthur Osborne's The Teachings of Ramana Maharshi in His Own "
           "Words; chunks = Layer-2 passages sharing a quotation with that section (his chunks and the originals he "
           "quotes). Built by utils/scripts/build_topic_map.py; used by chunk_retriever for teaching questions.")
    with open(os.path.join(DATA, "topic_map.json"), "w", encoding="utf-8") as fh:
        json.dump({"_doc": note, "topics": topics}, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(ROOT, "backend", "data_cache", "topic_map_review.tsv"), "w", encoding="utf-8") as fh:
        fh.writelines("\t".join(t) + "\n" for t in [("topic", "chunk_id", "shared_runs", "header"), *review])
    for t in topics:
        print(f"{len(t['chunks']):4}  {t['topic']}  (pdf pp. {t['pdf_pages'][0]}-{t['pdf_pages'][1]})")


if __name__ == "__main__":
    main()

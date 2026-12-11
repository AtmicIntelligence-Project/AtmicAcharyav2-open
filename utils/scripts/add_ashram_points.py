"""
One-off: add the numbered points of SriRamanasramam.docx (how Bhagavan shaped Ashram life) to
data/layer2_blind.jsonl as RAG_ashram_points.jsonl::<N>. Each point is a "N. Title" paragraph, its text,
then "Source Book:", "Chapter / Section:" and "Author / Recorder:" lines, which go into the header.
Other paragraphs are skipped. Embedded with AtmicEmbeddingv3 ("passage: " prefix, L2-normalised,
6 decimals; same as the rest of the file).
Re-runnable: earlier point records are replaced, not duplicated.

Usage: python utils/scripts/add_ashram_points.py [path/to/SriRamanasramam.docx]
"""
import json
import os
import re
import sys

import docx
from sentence_transformers import SentenceTransformer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(ROOT, "backend", "data", "layer2_blind.jsonl")
PREFIX = "RAG_ashram_points.jsonl::"
HEADER = "Influence of Sri Ramana Maharshi on Sri Ramanasramam"   # the document's title
_TITLE = re.compile(r"^(\d+)\.\s+(.{3,120})$")
_META = {"Source Book": "source", "Chapter / Section": "section", "Author / Recorder": "author"}


def points(path: str) -> list:
    """{n, title, text, source, section, author} for each numbered point, in document order."""
    out = []
    for p in (p.text.strip() for p in docx.Document(path).paragraphs):
        if m := _TITLE.match(p):
            out.append({"n": m[1], "title": m[2], "text": ""})
        elif out and (key := next((v for k, v in _META.items() if p.startswith(k + ":")), None)):
            out[-1][key] = p.split(":", 1)[1].strip()
        elif out and p and not out[-1]["text"]:
            out[-1]["text"] = p
    return [pt for pt in out if pt["text"]]


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "SriRamanasramam.docx")
    pts = points(src)
    texts = [f"{p['title']}: {p['text']}" for p in pts]
    assert pts and max(map(len, texts)) <= 1200, "point over chunk_max_chars (1200)"
    model = SentenceTransformer("SriRamanaAtmic/AtmicEmbeddingv3")
    vecs = model.encode(["passage: " + t for t in texts], batch_size=32, normalize_embeddings=True)

    rows = [r for r in map(json.loads, open(PATH, encoding="utf-8")) if not r["id"].startswith(PREFIX)]
    for p, text, v in zip(pts, texts, vecs):
        src = "; ".join(f"{k}: {p[key]}" for k, key in _META.items() if p.get(key))
        rows.append({
            "id": PREFIX + p["n"],
            "text": text,
            "header": f"{HEADER} [{src}]" if src else HEADER,
            "bm25_index": f"Sri Ramanasramam {p['title']}",
            "char_count": len(text),
            "bhagavan": False,
            "embedding": [round(float(x), 6) for x in v],
        })

    tmp = PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, PATH)
    print(f"wrote {PATH}: {len(pts)} points, {len(rows)} records")


if __name__ == "__main__":
    main()

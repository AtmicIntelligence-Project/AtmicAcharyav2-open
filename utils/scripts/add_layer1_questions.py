"""
One-off: give each Layer-1 quote that answers a question in a dialogue ("Talks with Sri Ramana Maharshi,
Talk 189: Maharshi's teaching is only an expression ...") the question it answers, found in the same
book's Layer-2 dialogue chunks ("He asked: Is Maharshi's teaching the same as Sankara's?"), as a
`question` field in data/layer1.jsonl. The quote text (what users see) is unchanged.
citation_retriever embeds and reranks question + quote (citation_retriever.match_text), so a user's
question can meet the dialogue's question. This script re-embeds those quotes' AtmicQuoterv3 `embedding`;
then run build_citation_v3_vecs.py for the AtmicEmbeddingv3 side.

Usage: python utils/scripts/add_layer1_questions.py [--dry-run]
"""
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "backend", "data")
L1 = os.path.join(DATA, "layer1.jsonl")

_Q = r"(?:D\.?|Q\.?|Question|Devotee|Disciple|Visitor|Questioner|P\. ?B\.|V\.|Mrs\. P\.)"
_A = r"(?:M\.?|B\.?|Bhagavan|Sri Bhagavan|Maharshi|Answer|Guru)"
_QMARK = re.compile(rf"(?:^|(?<=\s)){_Q}:\s")
_AMARK = re.compile(rf"(?:^|(?<=\s)){_A}:\s")
_SENT = re.compile(r"(?<=[.!?\"”])\s+")
_CUE = re.compile(r"\?|\b(?:asked|asks|question|questions|enquired|inquired|queried|wanted to know)\b", re.I)
_TRAIL = re.compile(r"[\s,;:—-]*\b(?:Sri )?(?:Bhagavan|Maharshi|he|He|she|She)\b[^.?!]{0,40}\b(?:said|replied|answered|remarked|observed)[^.?!]{0,20}$")
MAX_Q = 300


def norm(s: str) -> str:
    """Whitespace and quote marks only, so positions stay meaningful for slicing."""
    return " ".join(s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').split())


def title_of(header: str) -> str:
    return re.split(r",| \(", header)[0].strip()


def book_of(quote: str) -> str:
    """'Talks with Sri Ramana Maharshi, Talk 189: ...' -> 'Talks with Sri Ramana Maharshi'."""
    m = re.match(r"^([^:]{3,120}):\s", quote)
    return title_of(m[1]) if m else ""


def body_of(quote: str) -> str:
    m = re.match(r"^[^:]{3,120}:\s(.*)$", quote, re.S)
    return m[1] if m else quote


def dialogues() -> dict:
    """book title -> list of dialogue texts (chunks of one source passage joined in order)."""
    parts: dict = {}
    for f in ("layer2_biased.jsonl", "layer2_blind.jsonl"):
        for line in open(os.path.join(DATA, f), encoding="utf-8"):
            r = json.loads(line)
            if not r.get("header"):
                continue
            base = r["id"].split("__")[0]
            parts.setdefault(base, (title_of(r["header"]), []))[1].append((r["id"], r["text"]))
    books: dict = {}
    for title, chunks in parts.values():
        books.setdefault(title, []).append(norm(" ".join(t for _, t in sorted(chunks))))
    return books


def question_before(text: str, at: int) -> str:
    """The question an answer starting at `at` replies to: the last question turn since the previous
    answer turn (one turn further back if it is a bare "No!"), else the sentence(s) just before it."""
    before = text[:at]
    answers = [m.end() for m in _AMARK.finditer(before)]
    if answers and answers[-1] >= at - 2:   # this answer's own "M.: " marker
        answers.pop()
    marks = [m for m in _QMARK.finditer(before) if not answers or m.start() >= answers[-1] - 40]
    if marks:
        q = before[marks[-1].end():]
        q = _AMARK.split(q)[0]
        if len(q.strip()) < 20 and len(marks) > 1:   # "D.: No!" -> include the exchange before it
            q = before[marks[-2].end():]
    else:
        tail = before[answers[-1]:] if answers else before
        q = tail.split(" asked: ")[-1] if " asked: " in tail else " ".join(_SENT.split(tail)[-2:])
    q = " ".join(q.split()).rstrip(" \"'“,:-—")
    q = _TRAIL.sub("", q).rstrip(" \"'“,:-—")   # '... To this Bhagavan replied, "' -> '...'
    q = re.sub(rf"\s+(?:{_A}\.?|Smilingly)$", "", q).rstrip(" \"'“,:-—")   # "...Sankara's? M." / "...? Bhagavan"
    if len(q) > MAX_Q:   # keep the end (the question itself), from a sentence start
        q = q[-MAX_Q:]
        q = q[q.find(" ") + 1:] if not _SENT.search(q) else _SENT.split(q, 1)[-1]
    return q if len(q) >= 8 and _CUE.search(q) else ""   # narration before a remark is not a question


def find_question(rec: dict, books: dict) -> str:
    body = norm(body_of(rec["text"]))
    key = body[:80]
    if len(key) < 30:
        return ""
    for text in books.get(book_of(rec["text"]), ()):
        at = text.find(key)
        if at > 0:
            return question_before(text, at)
    return ""


def main() -> None:
    dry = "--dry-run" in sys.argv
    books = dialogues()
    recs = [json.loads(l) for l in open(L1, encoding="utf-8")]
    found = {}
    for r in recs:
        if r.get("bhagavan") and (q := find_question(r, books)):
            found[r["id"]] = q
    by_book: dict = {}
    for r in recs:
        b = book_of(r["text"]) or "(no book prefix)"
        tot, hit = by_book.get(b, (0, 0))
        by_book[b] = (tot + 1, hit + (r["id"] in found))
    for b, (tot, hit) in sorted(by_book.items(), key=lambda kv: -kv[1][0])[:15]:
        print(f"{hit:5} / {tot:5}  {b}")
    print(f"{len(found)} of {len(recs)} quotes get a question")
    if dry:
        import random
        random.seed(2)
        for rid in random.sample(sorted(found), 12) + [i for i in ("6358", "4776", "3320") if i in found]:
            r = next(x for x in recs if x["id"] == rid)
            print(f"\n[{rid}] Q: {found[rid]}\n      A: {r['text'][:160]}")
        return

    from sentence_transformers import SentenceTransformer
    sys.path.insert(0, os.path.join(ROOT, "backend"))
    os.environ.setdefault("JWT_SECRET", "x"); os.environ.setdefault("HF_API_URL", "x"); os.environ.setdefault("HF_API_TOKEN", "x")
    from citation_retriever import match_text
    from config import cfg
    todo = [r for r in recs if r["id"] in found or r.get("question")]
    for r in todo:
        r.pop("question", None)
        if r["id"] in found:
            r["question"] = found[r["id"]]
    model = SentenceTransformer(cfg.citation_quoter_model)
    vecs = model.encode([match_text(r) for r in todo], batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    for r, v in zip(todo, vecs):
        r["embedding"] = [round(float(x), 6) for x in v]
    shutil.copy2(L1, L1 + ".pre_questions")
    tmp = L1 + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, L1)
    print(f"wrote {L1}: {len(found)} questions, {len(todo)} quotes re-embedded; now run build_citation_v3_vecs.py")


if __name__ == "__main__":
    main()

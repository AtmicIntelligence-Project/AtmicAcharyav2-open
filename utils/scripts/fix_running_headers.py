"""
One-off: remove PDF running headers that the extraction merged into chunk text.

  1. "G.V. Subbaramayya" (page header of Sri Ramana Reminiscences) mid-sentence in that book's
     chunks, e.g. "as taught by G.V. Subbaramayya Swami Ramatirtha". Every occurrence inside the
     book is the header (the narrator calls himself "I"); other books name him legitimately and
     are not touched.
  2. "200 201 Talks with Sri Ramana Maharshi Volume II" page header in Talks chunks.

Fixes `text` and `bm25_index` (a leading "<label>: " is kept), `char_count`, and re-embeds only
the changed records with the production recipes:
  layer2 `embedding`            AtmicEmbeddingv3("passage: " + text)
  layer1 data_cache .npy row    AtmicEmbeddingv3("passage: " + text)
  layer1 `embedding`            AtmicQuoterv3(text)
Also fixes `text` in the FinalRetriever/layer2 source files so a rebuild doesn't bring them back.
Unchanged lines are written back byte for byte. Re-runnable (second run finds nothing).

Usage: python utils/scripts/fix_running_headers.py [--apply] [FinalRetriever/layer2 dir]
"""
import json
import os
import re
import sys

import numpy as np

B = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "backend")
APPLY = "--apply" in sys.argv
args = [a for a in sys.argv[1:] if a != "--apply"]
SRC = args[0] if args else "/Users/yashasvialladi/Documents/SriRamana/FinalRetriever/layer2"

GVS_BOOK = "Sri Ramana Reminiscences"
GVS_LABEL = "Sri Ramana Reminiscences (G.V. Subbaramayya): "
_GVS = re.compile(r"\s*G\.V\. Subbaramayya\s*")
_TALKS = re.compile(r"\s*\b\d{1,4} \d{1,4} Talks with Sri Ramana Maharshi Volume [IVX]+\b\s*")


def _clean(s: str, gvs: bool) -> str:
    label = ""
    if s.startswith(GVS_LABEL):           # keep the book label itself
        label, s = GVS_LABEL, s[len(GVS_LABEL):]
    if gvs:
        s = _GVS.sub(" ", s)
    s = _TALKS.sub(" ", s)
    return label + s.strip()


def fix_file(path: str, in_book, fields=("text", "bm25_index")) -> dict:
    """Rewrite changed lines of a jsonl in place; returns {line_no: record} for changed records."""
    lines = open(path, encoding="utf-8").readlines()
    changed = {}
    for i, line in enumerate(lines):
        if "Subbaramayya" not in line and "Talks with Sri Ramana Maharshi Volume" not in line:
            continue
        r = json.loads(line)
        gvs = in_book(r)
        new = {f: _clean(r[f], gvs) for f in fields if isinstance(r.get(f), str)}
        if all(new[f] == r[f] for f in new):
            continue
        print(f"\n{os.path.basename(path)}:{i} {r.get('id', r.get('chunk_id'))}")
        print(f"  - {r['text'][:400]}\n  + {new['text'][:400]}")
        if "char_count" in r and new["text"] != r["text"]:
            cc = int(r["char_count"]) - (len(r["text"]) - len(new["text"]))
            r["char_count"] = cc if isinstance(r["char_count"], int) else str(cc)
        r.update(new)
        changed[i] = r
    print(f"\n== {path}: {len(changed)} records changed")
    if APPLY and changed:
        for i, r in changed.items():
            lines[i] = json.dumps(r, ensure_ascii=False) + "\n"
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(lines)
        os.replace(tmp, path)
    return changed


def _vecs(model, texts):
    return model.encode(texts, batch_size=32, normalize_embeddings=True).astype(np.float32)


def main():
    l2_in_book = lambda r: r.get("header", "").startswith(GVS_BOOK)
    l1_in_book = lambda r: r.get("text", "").startswith(GVS_LABEL)
    src_in_book = lambda r: r.get("canonical_book", "").startswith(GVS_BOOK)

    # Re-embed before writing: changed records keep their line numbers, so embed, then rewrite.
    plan = []
    for name in ("layer2_blind.jsonl", "layer2_biased.jsonl"):
        plan.append(("l2", os.path.join(B, "data", name), l2_in_book))
    plan.append(("l1", os.path.join(B, "data", "layer1.jsonl"), l1_in_book))

    global APPLY
    apply, APPLY = APPLY, False      # dry pass first: collect changes, embed, then write
    # layer1 bm25_index is only a "<book> <chapter>" label (the name there is real), so text only
    found = [(kind, path, in_book, fix_file(path, in_book, fields=("text",) if kind == "l1" else ("text", "bm25_index")))
             for kind, path, in_book in plan]
    src_found = [(p, fix_file(p, src_in_book, fields=("text",)))
                 for p in (os.path.join(SRC, "RAG_devotees.jsonl"), os.path.join(SRC, "RAG_dialogues.jsonl"))
                 if os.path.exists(p)]
    if not apply:
        print("\nDry run. Re-run with --apply to write files and re-embed.")
        return
    APPLY = True

    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("SriRamanaAtmic/AtmicEmbeddingv3")
    quoter = None
    for kind, path, in_book, changed in found:
        if not changed:
            continue
        idx = sorted(changed)
        recs = [changed[i] for i in idx]
        ev = _vecs(emb, ["passage: " + r["text"] for r in recs])
        if kind == "l2":
            for r, v in zip(recs, ev):
                r["embedding"] = v.tolist()
        else:
            quoter = quoter or SentenceTransformer("SriRamanaAtmic/AtmicQuoterv3")
            qv = _vecs(quoter, [r["text"] for r in recs])
            for r, v in zip(recs, qv):
                r["embedding"] = v.tolist()
            npy_path = os.path.join(B, "data_cache", "citation_v3_vecs.npy")
            npy = np.load(npy_path)
            npy[idx] = ev
            np.save(npy_path, npy)
            print(f"updated {len(idx)} rows of {npy_path}")
        lines = open(path, encoding="utf-8").readlines()
        for i, r in zip(idx, recs):
            lines[i] = json.dumps(r, ensure_ascii=False) + "\n"
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(lines)
        os.replace(tmp, path)
        print(f"wrote {path} ({len(idx)} records re-embedded)")
    for p, changed in src_found:
        if changed:
            fix_file(p, src_in_book, fields=("text",))
            print(f"wrote {p}")


if __name__ == "__main__":
    main()

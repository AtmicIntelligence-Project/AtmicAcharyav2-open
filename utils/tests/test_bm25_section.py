import json
import os

import numpy as np
import pytest

import chunk_retriever as cr
import expansion

_DATA = os.path.join(os.path.dirname(cr.__file__), "data", "layer2_biased.jsonl")


def test_label_field_boost_synthetic():
    texts = ["the mind is restless and the Self is silent"] * 3 + ["verse twelve says the world is unreal"]
    labels = ["Sri Ramana Gita chapter 1", "Talks 12", "Day by Day", "Ulladu Narpadu Verse 12"]
    bm = cr.build_bm25(texts, labels)
    assert cr.bm25_norm(bm, "Ulladu Narpadu verse 12").argmax() == 3


@pytest.mark.skipif(not os.path.exists(_DATA), reason="layer2_biased.jsonl not present")
@pytest.mark.parametrize("query,label_part", [
    ("Ulladu Narpadu", "Forty Verses"),
    ("Naan Yar", "Who Am I"),
    ("Upadesa Undiyar", "Upadesa"),
])
def test_named_composition_hits_section_in_top3(query, label_part):
    labels, texts = [], []
    with open(_DATA, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            labels.append(r["bm25_index"])
            texts.append(r["text"])
    bm = cr.build_bm25(texts, labels)
    top3 = cr.bm25_norm(bm, expansion.expand(query)).argsort()[::-1][:3]
    assert any(label_part.lower() in labels[i].lower() for i in top3), [labels[i] for i in top3]


def test_verse_numbers():
    assert cr.verse_numbers("What does verse 5 of Upadesa Saram say?") == {"5"}
    assert cr.verse_numbers("Upadesa Saram stanza 15, Sloka 3") == {"15", "3"}
    assert cr.verse_numbers("Forty Verses on Reality") == frozenset()


def test_named_verse_ranks_first_with_dense_scores(monkeypatch):
    # dense favours verse 23; BM25 + the verse boost put the named verse 5 first in the RRF.
    meta = [{"id": f"RAG_compositions.jsonl::{n}", "text": t, "bm25_index": l, "bhagavan": False, "corpus": "anchor_biased"}
            for n, (t, l) in enumerate([("Action yields fruit by the Lord's ordinance.", "Upadesa Saram verse 23 says"),
                                        ("Action yields fruit; worship of God purifies the mind.", "Upadesa Saram verse 5 says"),
                                        ("The mind is restless.", "Talks 12"),
                                        ("Silence is the highest teaching.", "Day by Day")])]
    vecs = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    monkeypatch.setattr(cr, "_meta", meta + [dict(meta[2], corpus="anchor_blind")])
    monkeypatch.setattr(cr, "_vecs", np.vstack([vecs, vecs[2:3]]))
    monkeypatch.setattr(cr, "_ranges", {"anchor_biased": (0, 4), "anchor_blind": (4, 5)})
    monkeypatch.setattr(cr, "_bm25", {"anchor_biased": cr.build_bm25([m["text"] for m in meta], [m["bm25_index"] for m in meta]),
                                      "anchor_blind": cr.build_bm25([meta[2]["text"]], [""])})
    monkeypatch.setattr(cr, "_verses", [cr.verse_numbers(m["bm25_index"]) for m in meta])
    monkeypatch.setattr(cr, "_bh_idx", np.array([], dtype=int))
    monkeypatch.setattr(cr.embedder, "embed_query", lambda q: [1.0, 0.0])
    monkeypatch.setattr(cr.cfg, "chunk_verse_boost", 0.2)
    assert cr.retrieve_chunks("What does verse 5 of Upadesa Saram say?")[0][0].uid.endswith("::1")

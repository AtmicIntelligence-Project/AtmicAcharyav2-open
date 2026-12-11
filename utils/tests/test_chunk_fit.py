from dataclasses import dataclass

import conftest  # noqa: F401
from chunk_fit import fit_chunks
from config import cfg


@dataclass
class C:
    chunk_id: str
    text: str
    is_ledger: bool = False


def sents(n, tag):  # n sentences of ~50 chars
    return " ".join(f"{tag} sentence number {i} is here ok." .ljust(50, "x")[:49] + "." for i in range(n))


def test_within_budget_untouched():
    out = fit_chunks([C("a", "One. Two."), C("b", "Three."), C("c", "Four.")])
    assert [c.text for c in out] == ["One. Two.", "Three.", "Four."]


def test_single_turn_over_budget_splits_longer_of_top2():
    L = cfg.chunk_max_chars
    a, b, c = C("a", sents(60, "a")), C("b", sents(10, "b")), C("c", sents(60, "c"))
    assert len(a.text) + len(b.text) + len(c.text) > 3 * L and len(a.text) > L
    out = fit_chunks([a, b, c])
    assert len(out) == 3 and [x.chunk_id for x in out][0].startswith("a#p")
    assert all(len(x.text) <= L and x.text.endswith(".") for x in out)


def test_multi_turn_splits_top_into_two_and_keeps_ledger():
    L = cfg.chunk_max_chars
    out = fit_chunks([C("a", sents(100, "a")), C("b", sents(100, "b")), C("led", "hist", True)])
    assert len(out) == 3 and out[-1].is_ledger and out[0].chunk_id == "a#p1"
    assert all(len(x.text) <= L and x.text.endswith(".") for x in out[:2])

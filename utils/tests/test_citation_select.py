import numpy as np

from citation_retriever import select_hits


def test_anchor_is_next_step_and_display_capped():
    meta = [{"id": str(i), "text": f"t{i}"} for i in range(3)]
    emb = np.array([0.5, 0.9, 0.2])
    hits = select_hits({}, emb, [0.9, 0.8, 0.1], np.array([0, 1, 2]), meta, 2, 0.85)
    assert [h.citation_id for h in hits] == ["0", "1"]          # rerank order
    anchor = [h for h in hits if h.is_anchor]
    assert len(anchor) == 1 and anchor[0].citation_id == "0" and anchor[0].next_step_flag
    assert [h.display_flag for h in hits] == [True, False]       # displayed only above the rerank threshold


def test_overlap_bonus_reorders_but_keeps_raw_rerank():
    meta = [{"id": str(i), "text": f"t{i}"} for i in range(2)]
    q = np.array([0.5, 0.5])
    hits = select_hits({}, q, [0.80, 0.78], np.array([0, 1]), meta, 2, 0.4, bonus=[0.0, 0.05])
    assert [h.citation_id for h in hits] == ["1", "0"] and hits[0].rerank_score == 0.78


def test_terms_in_folds_diacritics_and_skips_short():
    import glossary
    assert "abhyasa" in glossary.terms_in("Abhyāsa is practice")
    assert "yoga" not in glossary.terms_in("yoga")
    assert glossary.terms_in("ego and kala", 4) == {"kala"}

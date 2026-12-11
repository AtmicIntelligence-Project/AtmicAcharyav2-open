from types import SimpleNamespace as NS

import pytest

from postprocess import build_final_response, compute_reliability, reliability_band


# Odds-calibrated boundaries (postprocess.reliability_band): 1-in-5 risk of wrong
# retrieval at 0.50, 1-in-20 at 0.68, 1-in-80 at 0.85.
@pytest.mark.parametrize("score,label", [
    (0.99, "Very High"), (0.851, "Very High"), (0.85, "High"), (0.68, "High"),
    (0.679, "Medium"), (0.50, "Medium"), (0.499, "Low"), (0.0, "Low"),
])
def test_bands(score, label):
    assert reliability_band(score) == label


def test_bands_are_monotonic_and_cover_the_whole_range():
    order = ["Low", "Medium", "High", "Very High"]
    seen = [reliability_band(x / 1000) for x in range(0, 1001)]
    ranks = [order.index(b) for b in seen]
    assert ranks == sorted(ranks), "a higher score must never give a lower band"
    assert set(seen) == set(order), "every band must be reachable"


def test_reviewer_corrected_scores_land_in_the_band_they_asked_for():
    """The scores the expert reviewers explicitly re-banded, from the Oct-2026 batches."""
    for score in (0.5013, 0.5019, 0.5063, 0.5106, 0.5218, 0.5222, 0.5314, 0.5392, 0.5484):
        assert reliability_band(score) == "Medium", score      # were shown "Low"
    assert reliability_band(0.6934) == "High"                   # was shown "Medium"


def test_mean_over_displayed_l1_and_non_ledger_l2():
    cits = [NS(rerank_score=0.9, display_flag=True), NS(rerank_score=0.1, display_flag=False)]
    chunks = [NS(rerank_score=0.7), NS(rerank_score=0.8), NS(rerank_score=0.0, is_ledger=True)]
    assert compute_reliability(cits, chunks) == (0.8, "High")
    assert compute_reliability([], []) == (0.0, "Low")


def test_structured_response():
    cit = NS(text="Who am I?", source_reference="Talks, Talk 1", label="", display_flag=True)
    r = build_final_response("Body.", [cit], 0.9, "Very High")
    assert r["quote_label"] == "Quotes From Bhagavan/Muruganar:"
    assert r["quotes"] == [{"text": "Who am I?", "source": "Talks, Talk 1"}]
    assert r["reliability"] == "Very High" and r["explanation"] == "Body."
    assert r["text"].startswith("Quotes From Bhagavan/Muruganar:\n")
    assert "Explanation: \nBody." in r["text"] and r["text"].endswith("Reliability: Very High (0.90)")
    assert r["explanation_header"] == "Explanation:"

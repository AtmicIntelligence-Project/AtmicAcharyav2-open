import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import topic  # noqa: E402


def fake_embed(texts):  # 2-d toy: 'bio' texts near x-axis, 'arunachala' near y-axis
    return [[1.0, 0.1] if "born" in t else [0.1, 1.0] for t in texts]


def test_centroids_and_nearest():
    labels, cents = topic.build_centroids(
        [("bio", "he was born"), ("bio", "born in 1879"), ("arunachala", "the hill")], fake_embed
    )
    assert labels == ["arunachala", "bio"]
    assert topic.nearest([0.9, 0.0], labels, cents) == "bio"
    assert topic.nearest([0.0, 2.0], labels, cents) == "arunachala"


def test_classify_missing_file_returns_none():
    topic._cache = None
    assert topic.classify([1.0, 0.0], path="/nonexistent.npz") is None

"""Semantic cache evaluation checks that don't need the embedding model."""

import math

import pytest

from cache import evaluate


def test_cases_are_balanced_and_unique():
    assert len(evaluate.SHOULD_HIT) == len(evaluate.SHOULD_NOT_HIT) >= 20
    pairs = evaluate.SHOULD_HIT + evaluate.SHOULD_NOT_HIT
    assert len(set(pairs)) == len(pairs)
    for cached, new in pairs:
        assert cached.strip() and new.strip() and cached != new


def test_cosine_distance():
    assert evaluate.cosine_distance([1, 0], [1, 0]) == pytest.approx(0)
    assert evaluate.cosine_distance([1, 0], [0, 1]) == pytest.approx(1)
    assert evaluate.cosine_distance([1, 0], [-1, 0]) == pytest.approx(2)
    assert evaluate.cosine_distance([3, 4], [6, 8]) == pytest.approx(0)  # length doesn't matter


def test_score_counts_the_threshold_itself_as_a_hit():
    result = evaluate.score([0.05, 0.1, 0.2], [0.1, 0.3], threshold=0.1)
    assert (result["hits"], result["false_hits"]) == (2, 1)
    assert result["hit_rate"] == pytest.approx(2 / 3)
    assert result["false_hit_rate"] == pytest.approx(0.5)


def test_distances_normalize_whitespace_like_the_cache():
    seen = []

    def embed_many(texts):
        seen.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    evaluate.distances(embed_many, [("  How do I\nreset it? ", "reset")])
    assert seen == ["How do I reset it?", "reset"]


def test_evaluate_lists_misses_and_wrong_hits(monkeypatch):
    monkeypatch.setattr(evaluate, "SHOULD_HIT", [("a", "a2"), ("b", "b2")])
    monkeypatch.setattr(evaluate, "SHOULD_NOT_HIT", [("c", "c2"), ("d", "d2")])
    # a2 is close to a, b2 far from b, c2 close to c (a wrong hit), d2 far from d
    angle = {"a": 0, "a2": 0.1, "b": 0, "b2": 1.2, "c": 0, "c2": 0.2, "d": 0, "d2": 1.5}

    def embed_many(texts):
        return [[math.cos(angle[t]), math.sin(angle[t])] for t in texts]

    result = evaluate.evaluate(embed_many, threshold=0.05, sweep=(0.01, 1.0))
    assert result["hit_rate"] == 0.5 and result["false_hit_rate"] == 0.5
    assert [c["new"] for c in result["missed"]] == ["b2"]
    assert [c["new"] for c in result["wrong_hits"]] == ["c2"]
    assert [row["hits"] for row in result["sweep"]] == [1, 2]
    assert [row["false_hits"] for row in result["sweep"]] == [0, 2]

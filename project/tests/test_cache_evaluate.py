"""Semantic cache evaluation checks that don't need the embedding model."""

import argparse
import json
import math
from types import SimpleNamespace

import pytest

from cache import evaluate, semantic


def test_there_are_20_or_more_cases_of_each_and_all_are_unique():
    assert len(evaluate.SHOULD_HIT) >= 20 and len(evaluate.SHOULD_NOT_HIT) >= 20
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


def test_questions_the_cache_turns_away_never_hit_like_in_the_cache():
    def embed_many(texts):
        return [[1.0, 0.0] for _ in texts]  # all the same meaning

    cases = [
        ("What is 17 + 25?", "What is 17 * 25?"),
        ("What is 17 + 25?", "What's 17 + 25?"),  # a number: only the same words hit
        ("What is x + y?", "What is x * y?"),
        ("What is x + y?", "What's x + y?"),
        ("Is the list empty?", "Is the list not empty?"),
        ("Is Python faster than Java?", "Is Java faster than Python?"),
        ("Is FastAPI thread safe?", "Is FastAPI thread unsafe?"),
        ("In Python, how do I reverse a list?", "How do I reverse a list in Python?"),
        ("How do I select users who are admins and active?", "How do I select users who are admins or active?"),
        ("What does tar -C do?", "What does tar -c do"),
        ("What does tar -C do?", "what does tar -C do"),
    ]
    assert evaluate.distances(embed_many, cases) == [
        math.inf, math.inf, math.inf, 0, math.inf, math.inf, math.inf, 0, math.inf, math.inf, 0
    ]


def test_evaluate_lists_misses_and_wrong_hits(monkeypatch):
    monkeypatch.setattr(evaluate, "SHOULD_HIT", [("a", "aa"), ("b", "bb")])
    monkeypatch.setattr(evaluate, "SHOULD_NOT_HIT", [("c", "cc"), ("d", "dd")])
    # aa is close to a, bb far from b, cc close to c (a wrong hit), dd far from d
    angle = {"a": 0, "aa": 0.1, "b": 0, "bb": 1.2, "c": 0, "cc": 0.2, "d": 0, "dd": 1.5}

    def embed_many(texts):
        return [[math.cos(angle[t]), math.sin(angle[t])] for t in texts]

    result = evaluate.evaluate(embed_many, threshold=0.05, sweep=(0.01, 1.0))
    assert result["hit_rate"] == 0.5 and result["false_hit_rate"] == 0.5
    assert [c["new"] for c in result["missed"]] == ["bb"]
    assert [c["new"] for c in result["wrong_hits"]] == ["cc"]
    assert [row["hits"] for row in result["sweep"]] == [1, 2]
    assert [row["false_hits"] for row in result["sweep"]] == [0, 2]


def test_a_pair_never_compared_has_no_distance_so_the_result_is_standard_json(monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "SHOULD_HIT", [("What is 17 + 25?", "What is 17 * 25?"), ("b", "bb")])
    monkeypatch.setattr(evaluate, "SHOULD_NOT_HIT", [("c", "cc")])
    angle = {"What is 17 + 25?": 0, "What is 17 * 25?": 0, "b": 0, "bb": 1.2, "c": 0, "cc": 1.5}

    def embed_many(texts):
        return [[math.cos(angle[t]), math.sin(angle[t])] for t in texts]

    result = evaluate.evaluate(embed_many, threshold=0.04, sweep=(0.04,))
    assert [(c["new"], c["distance"]) for c in result["missed"]] == [("What is 17 * 25?", None), ("bb", 0.6376)]
    json.dumps(result, allow_nan=False)  # raises for inf or NaN, which JSON doesn't have

    evaluate._print(result)  # still shown as inf, after the pairs that were compared
    missed = capsys.readouterr().out.split("would miss")[1].splitlines()[1:3]
    assert missed == ["  0.638  'b' -> 'bb'", "  inf  'What is 17 + 25?' -> 'What is 17 * 25?'"]


def test_threshold_argument():
    assert evaluate._threshold("0") == 0 and evaluate._threshold("0.15") == 0.15 and evaluate._threshold("2") == 2
    for bad in ["nan", "inf", "-0.1", "2.5", "", "a lot"]:  # nan and inf would also print NaN and Infinity
        with pytest.raises(argparse.ArgumentTypeError):
            evaluate._threshold(bad)


@pytest.mark.parametrize("threshold", ["nan", "inf", "-1", "3"])
def test_the_command_line_turns_away_a_bad_threshold_before_loading_the_model(monkeypatch, capsys, threshold):
    monkeypatch.setattr(semantic, "_get_vectorizer", lambda: pytest.fail("the model was loaded"))

    with pytest.raises(SystemExit) as exc:
        evaluate.cli(["--threshold", threshold])

    assert exc.value.code == 2
    assert f"--threshold: expected a number from 0 to 2, got {threshold!r}" in capsys.readouterr().err


@pytest.mark.parametrize("threshold", ["0", "2"])
def test_the_command_line_takes_a_threshold_of_0_or_2(monkeypatch, capsys, threshold):
    # the configured threshold is then 0.04, which --threshold wins over
    monkeypatch.delenv("SEMANTIC_CACHE_DISTANCE_THRESHOLD", raising=False)
    vectorizer = SimpleNamespace(embed_many=lambda texts: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(semantic, "_get_vectorizer", lambda: vectorizer)

    evaluate.cli(["--threshold", threshold, "--json"])

    assert json.loads(capsys.readouterr().out)["threshold"] == float(threshold)


def test_the_command_line_prints_standard_json(monkeypatch, capsys):
    monkeypatch.delenv("SEMANTIC_CACHE_DISTANCE_THRESHOLD", raising=False)
    vectorizer = SimpleNamespace(embed_many=lambda texts: [[1.0, 0.0] for _ in texts])  # all the same meaning
    monkeypatch.setattr(semantic, "_get_vectorizer", lambda: vectorizer)

    evaluate.cli(["--json"])

    def not_json(name):
        raise ValueError(f"{name} isn't JSON")

    result = json.loads(capsys.readouterr().out, parse_constant=not_json)
    assert result["threshold"] == semantic.DEFAULT_DISTANCE_THRESHOLD
    assert None in [case["distance"] for case in result["missed"]]  # rewordings the cache never compares

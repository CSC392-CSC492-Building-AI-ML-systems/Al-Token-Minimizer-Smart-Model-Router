"""kb.benchmark's doc sets, answer check and summary, without Gemini calls."""

import os
from types import SimpleNamespace

import pytest

from kb import benchmark
from kb.evaluate import CASES

os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")  # run() imports main, which needs one


@pytest.fixture
def results_dir(monkeypatch, tmp_path):
    """Where run() saves. It sets these variables for main; monkeypatch puts them back after the test."""
    monkeypatch.setattr(benchmark, "RESULTS_DIR", tmp_path / "results")
    for name in ("TELEMETRY_DB_PATH", "SEMANTIC_CACHE_ENABLED"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    return tmp_path / "results"


def test_every_fastapi_eval_question_has_answer_keywords():
    assert set(benchmark.ANSWERS) == {question for question, _, _ in CASES}


@pytest.mark.parametrize("docs", list(benchmark.DOC_SETS))
def test_every_question_has_a_keyword_from_its_docs(docs):
    benchmark.check_cases(docs)  # raises if a page was edited and a keyword is gone


def test_zorbit_has_25_distinct_questions():
    _, cases = benchmark.DOC_SETS["zorbit"]
    assert len({question for question, _ in cases}) == 25


def test_answer_check_ignores_case():
    assert benchmark.is_correct(("/docs",), "Open /DOCS in a browser")
    assert not benchmark.is_correct(("/docs",), "Check the README")


def test_summary_averages_only_successful_requests():
    row = {"input_tokens": 100, "output_tokens": 10, "thought_tokens": 5, "total_tokens": 115, "latency_ms": 1.0}
    results = [
        {**row, "mode": "whole", "status": "ok", "correct": True},
        {**row, "mode": "whole", "status": "upstream_error", "correct": False, "total_tokens": None},
        {**row, "mode": "chunks", "status": "ok", "correct": False, "total_tokens": 15},
    ]
    summary = benchmark.summarize(results, ("chunks", "whole"))
    assert summary["whole"] == {"requests": 2, "failed": 1, "correct": 1, "input_tokens": 100, "output_tokens": 10,
                                "thought_tokens": 5, "total_tokens": 115, "latency_ms": 1.0}
    assert summary["chunks"]["total_tokens"] == 15
    assert summary["chunks"]["correct"] == 0
    assert "none" not in summary


def test_the_report_has_no_averages_for_a_mode_whose_requests_all_failed():
    # 0 tokens would make it look like the cheapest mode
    ok = {"mode": "chunks", "status": "ok", "correct": True, "input_tokens": 100, "output_tokens": 10,
          "thought_tokens": None, "total_tokens": 110, "latency_ms": 900.0}
    failed = {"mode": "whole", "status": "upstream_error", "correct": False, "input_tokens": None,
              "output_tokens": None, "thought_tokens": None, "total_tokens": None, "latency_ms": 30000.0}
    lines = benchmark.report(benchmark.summarize([ok, failed, failed], ("chunks", "whole"))).splitlines()

    table = {line.split()[0]: line.split()[1:] for line in lines[1:6]}
    assert table == {
        "input_tokens": ["100", "-"],
        "output_tokens": ["10", "-"],
        "thought_tokens": ["-", "-"],  # Gemini didn't report any
        "total_tokens": ["110", "-"],
        "latency_ms": ["900", "-"],
    }
    assert lines[6].split() == ["correct", "1/1", "0/0"]
    assert lines[7] == "failed requests: {'whole': 2}"


@pytest.mark.parametrize("options", [
    {"limit": 0},  # ran every question
    {"limit": -1},  # ran all but the last
    {"retries": -1},  # asked nothing, then crashed
    {"delay": -1},  # failed after the first call
    {"backoff": -1},  # failed after the first 429
    {"delay": float("nan")},
])
def test_run_stops_before_any_call_on_options_that_would_waste_it(options, results_dir, monkeypatch):
    monkeypatch.setattr(benchmark, "ask", lambda *args: pytest.fail("asked Gemini"))
    with pytest.raises(SystemExit):
        benchmark.run("zorbit", modes=("none",), **options)
    assert not results_dir.exists()


def test_a_limit_runs_only_the_first_questions(results_dir, monkeypatch):
    asked = []

    def ask(main, question, mode, whole, index, retries, backoff):
        asked.append((question, mode))
        record = SimpleNamespace(status="ok", input_tokens_reported=10, output_tokens=2, thought_tokens=None,
                                 total_tokens=12, latency_total_ms=5.0)
        return "an answer", record, 0.0

    monkeypatch.setattr(benchmark, "ask", ask)
    summary = benchmark.run("zorbit", modes=("none", "whole"), limit=2, delay=0)

    _, cases = benchmark.DOC_SETS["zorbit"]
    assert asked == [(question, mode) for question, _ in cases[:2] for mode in ("none", "whole")]
    assert summary["whole"]["requests"] == 2
    (run_dir,) = results_dir.iterdir()
    assert len((run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 4

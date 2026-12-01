"""kb.benchmark's doc sets, answer check and summary, without Gemini calls."""

import json
import os
import signal
import time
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
        {**row, "question": "q1", "mode": "whole", "status": "ok", "correct": True},
        {**row, "question": "q2", "mode": "whole", "status": "upstream_error", "correct": False, "total_tokens": None},
        {**row, "question": "q1", "mode": "chunks", "status": "ok", "correct": False, "total_tokens": 15},
    ]
    summary = benchmark.summarize(results, ("chunks", "whole"))
    assert summary["whole"] == {"requests": 2, "failed": 1, "compared": 1, "correct": 1, "input_tokens": 100,
                                "output_tokens": 10, "thought_tokens": 5, "total_tokens": 115, "latency_ms": 1.0}
    assert summary["chunks"]["total_tokens"] == 15
    assert summary["chunks"]["correct"] == 0
    assert "none" not in summary


def test_the_report_has_no_averages_for_a_mode_whose_requests_all_failed():
    # 0 tokens would make it look like the cheapest mode
    ok = {"mode": "chunks", "status": "ok", "correct": True, "input_tokens": 100, "output_tokens": 10,
          "thought_tokens": None, "total_tokens": 110, "latency_ms": 900.0}
    failed = {"mode": "whole", "status": "upstream_error", "correct": False, "input_tokens": None,
              "output_tokens": None, "thought_tokens": None, "total_tokens": None, "latency_ms": 30000.0}
    results = [{**row, "question": question} for row in (ok, failed) for question in ("q1", "q2")]
    lines = benchmark.report(benchmark.summarize(results, ("chunks", "whole")), results).splitlines()

    table = {line.split()[0]: line.split()[1:] for line in lines[1:6]}
    assert table == {
        "input_tokens": ["100", "-"],
        "output_tokens": ["10", "-"],
        "thought_tokens": ["-", "-"],  # Gemini didn't report any
        "total_tokens": ["110", "-"],
        "latency_ms": ["900", "-"],
    }
    assert lines[6].split() == ["correct", "2/2", "0/0"]
    # whole answered none, so it doesn't take chunks' questions away (none was answered in every mode)
    assert lines[7:] == ["over the 2 of 2 questions answered in every mode but 'whole', which answered no questions",
                         "failed requests: {'whole': 2}",
                         "  whole  upstream_error   q1",
                         "  whole  upstream_error   q2"]


def test_every_mode_is_averaged_over_the_questions_every_mode_answered():
    # q2 is the big one, and its whole-docs request timed out. Over each mode's own answers,
    # none and chunks would count it and whole wouldn't: whole would look cheaper than it is
    def row(question, mode, tokens, correct=True):
        return {"question": question, "mode": mode, "status": "ok", "correct": correct, "input_tokens": tokens - 5,
                "output_tokens": 5, "thought_tokens": None, "total_tokens": tokens, "latency_ms": tokens * 10.0}

    timed_out = {"question": "q2", "mode": "whole", "status": "timeout", "correct": False, "input_tokens": None,
                 "output_tokens": None, "thought_tokens": None, "total_tokens": None, "latency_ms": 120000.0}
    results = [row("q1", "none", 10), row("q1", "chunks", 100), row("q1", "whole", 1000),
               row("q2", "none", 90, correct=False), row("q2", "chunks", 900), timed_out,
               row("q3", "none", 20), row("q3", "chunks", 200), row("q3", "whole", 2000, correct=False)]
    summary = benchmark.summarize(results)

    assert {mode: summary[mode]["total_tokens"] for mode in benchmark.MODES} == {"none": 15, "chunks": 150, "whole": 1500}
    assert {mode: summary[mode]["latency_ms"] for mode in benchmark.MODES} == {"none": 150, "chunks": 1500, "whole": 15000}
    assert {mode: summary[mode]["correct"] for mode in benchmark.MODES} == {"none": 2, "chunks": 2, "whole": 1}
    assert summary["whole"]["requests"] == 3 and summary["whole"]["failed"] == 1  # every request still counts here
    lines = benchmark.report(summary, results).splitlines()
    assert lines[6].split() == ["correct", "2/2", "2/2", "1/2"]
    assert lines[7:] == ["over the 2 of 3 questions answered in every mode",
                         "failed requests: {'whole': 1}",
                         "  whole  timeout          q2"]


@pytest.mark.parametrize("options", [
    {"limit": 0},  # ran every question
    {"limit": -1},  # ran all but the last
    {"retries": -1},  # asked nothing, then crashed
    {"delay": -1},  # failed after the first call
    {"backoff": -1},  # failed after the first 429
    {"delay": float("nan")},
    {"delay": float("inf")},  # longer than time.sleep can wait: failed after the first call too
    {"delay": 1e10},
    {"delay": benchmark.MAX_WAIT + 1},
    {"backoff": float("inf")},  # and these after the first 429
    {"backoff": 1e10},
    {"backoff": benchmark.MAX_WAIT + 1},
])
def test_run_stops_before_any_call_on_options_that_would_waste_it(options, results_dir, monkeypatch):
    monkeypatch.setattr(benchmark, "ask", lambda *args: pytest.fail("asked Gemini"))
    with pytest.raises(SystemExit):
        benchmark.run("zorbit", modes=("none",), **options)
    assert not results_dir.exists()


def test_run_takes_the_longest_wait_allowed(results_dir, monkeypatch):
    waits = []
    monkeypatch.setattr(benchmark.time, "sleep", waits.append)
    monkeypatch.setattr(benchmark, "ask", lambda *args: ("an answer", SimpleNamespace(
        status="ok", input_tokens_reported=10, output_tokens=2, thought_tokens=None, total_tokens=12,
        latency_total_ms=5.0), 0.0))
    benchmark.run("zorbit", modes=("none",), limit=1, delay=benchmark.MAX_WAIT, backoff=benchmark.MAX_WAIT)
    assert waits == [benchmark.MAX_WAIT]


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs signal.setitimer")
def test_time_sleep_can_do_the_longest_wait_allowed():
    # the real time.sleep, woken by a timer: threading.TIMEOUT_MAX, the limit before, raised
    # OSError at once on Linux, and anything over about 9.2e9 seconds OverflowError everywhere
    class Woken(Exception):
        pass

    def wake(*args):
        raise Woken

    previous = signal.signal(signal.SIGALRM, wake)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.05)
        with pytest.raises(Woken):
            time.sleep(benchmark.MAX_WAIT)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.parametrize("backoff, retries, waits", [
    (20.0, 4, [20.0, 40.0, 80.0, 160.0]),  # each wait twice the one before
    (30_000.0, 4, [30_000.0, 60_000.0, benchmark.MAX_WAIT, benchmark.MAX_WAIT]),  # but no longer than MAX_WAIT
    (0.0, 1100, [0.0] * 1100),  # 0 * 2**1024 raised OverflowError, so a run with no backoff crashed
])
def test_the_wait_after_a_429_doubles_up_to_the_longest_allowed(backoff, retries, waits, monkeypatch):
    def rate_limited(record, *args):
        record.http_status = 429
        raise RuntimeError("429 Too Many Requests")

    slept = []
    monkeypatch.setattr(benchmark.time, "sleep", slept.append)
    main = SimpleNamespace(MODEL="gemini-test", _answer=rate_limited)
    answer, record, _ = benchmark.ask(main, "a question", "none", (), None, retries, backoff)
    assert (answer, record.http_status) == ("", 429)
    assert slept == waits


@pytest.mark.parametrize("status, http_status, asked", [
    ("upstream_error", 429, 2),  # rate limited
    ("upstream_error", 500, 2),  # overloaded (503 "model overloaded" is common) or out of time,
    ("upstream_error", 502, 2),  # as benchmark/run.py and comparison_benchmark retry
    ("upstream_error", 503, 2),
    ("upstream_error", 504, 2),
    ("upstream_error", 400, 1),  # the same request would fail the same way
    ("timeout", None, 1),  # the Gemini SDK never retried these either
    ("connection_error", None, 1),
])
def test_a_rate_limited_or_overloaded_request_is_asked_again(status, http_status, asked, monkeypatch):
    tries = []

    def fails_once(record, *args):
        tries.append(record)
        if len(tries) == 1:
            record.status, record.http_status = status, http_status
            raise RuntimeError("Gemini failed")
        record.status = "ok"
        return "an answer"

    slept = []
    monkeypatch.setattr(benchmark.time, "sleep", slept.append)
    main = SimpleNamespace(MODEL="gemini-test", _answer=fails_once)
    answer, record, _ = benchmark.ask(main, "a question", "none", (), None, 4, 20.0)
    assert len(tries) == asked
    assert (answer, record.status) == (("an answer", "ok") if asked == 2 else ("", status))
    assert slept == [20.0] * (asked - 1)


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


def test_a_run_saves_which_requests_failed(results_dir, monkeypatch):
    # every request of the none mode times out
    def ask(main, question, mode, whole, index, retries, backoff):
        if mode == "none":
            record = SimpleNamespace(status="timeout", input_tokens_reported=None, output_tokens=None,
                                     thought_tokens=None, total_tokens=None, latency_total_ms=120000.0)
            return "", record, 0.0
        record = SimpleNamespace(status="ok", input_tokens_reported=10, output_tokens=2, thought_tokens=None,
                                 total_tokens=12, latency_total_ms=5.0)
        return "an answer", record, 0.0

    monkeypatch.setattr(benchmark, "ask", ask)
    benchmark.run("zorbit", modes=("none", "whole"), limit=2, delay=0)

    _, cases = benchmark.DOC_SETS["zorbit"]
    (run_dir,) = results_dir.iterdir()
    report = (run_dir / "report.txt").read_text(encoding="utf-8").splitlines()
    assert report[7:] == ["over the 2 of 2 questions answered in every mode but 'none', which answered no questions",
                          "failed requests: {'none': 2}",
                          *(f"  {'none':<6} {'timeout':<16} {question}" for question, _ in cases[:2])]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["summary"]
    assert {mode: (row["requests"], row["failed"], row["compared"]) for mode, row in summary.items()} == {
        "none": (2, 2, 0), "whole": (2, 0, 2)}

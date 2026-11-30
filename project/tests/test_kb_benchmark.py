"""kb.benchmark's doc sets, answer check and summary, without Gemini calls."""

import pytest

from kb import benchmark
from kb.evaluate import CASES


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

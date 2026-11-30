"""KB vs paste benchmark checks. Gemini and the embedding model are faked."""

import json
import math
import os
import re

import pytest

os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")  # main.py needs one at import

import main  # noqa: E402
from kb.load import CORPUS_DIR, load_corpus  # noqa: E402
from kb_benchmark import run as kb_run  # noqa: E402
from kb_benchmark.cases import QUESTIONS, SCENARIOS  # noqa: E402
from tests.test_post_ask import ok_reply  # noqa: E402

PAGES = {page.name: page for page in load_corpus(CORPUS_DIR)}


def fake_embed(texts):
    """Bag-of-words vectors over a small hashed vocabulary, normalized."""
    vectors = []
    for text in texts:
        vector = [0.0] * 64
        for word in re.findall(r"[a-z_]+", text.lower()):
            vector[sum(map(ord, word)) % 64] += 1
        norm = math.sqrt(sum(v * v for v in vector)) or 1
        vectors.append([v / norm for v in vector])
    return vectors


@pytest.fixture(autouse=True)
def fake_token_counter(monkeypatch):
    monkeypatch.setattr(main.model_package.tokenizer, "count", lambda text: len(text.split()))


def test_questions_are_answerable_from_their_pages():
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids))
    for question in QUESTIONS:
        assert question["evidence"] in PAGES[question["page"]].text, question["id"]
        assert question["answer"]
        assert any(question["page"] in pages for pages in SCENARIOS.values())


def test_jobs_cover_each_scenario_question_and_condition():
    jobs = kb_run.jobs_for(["1-page", "2-pages"], repeats=2)
    one_page = sum(q["page"] in SCENARIOS["1-page"] for q in QUESTIONS)
    assert len(jobs) == (one_page + len(QUESTIONS)) * 2 * 2


def test_the_kb_holds_only_the_uploaded_pages():
    chunks, vectors = kb_run.make_index([PAGES["tutorial-query-params.md"]], "token", fake_embed)
    assert chunks and len(chunks) == len(vectors)
    assert {chunk["page"] for chunk in chunks} == {"tutorial-query-params.md"}


def test_answer_check():
    assert kb_run.answer_passes("Give it a default of None.", ("None",))
    assert kb_run.answer_passes("Declare it first.", ("before", "first"))
    assert not kb_run.answer_passes("Use a default value.", ("None",))


def test_run_sends_full_pages_or_scenario_chunks_and_writes_a_report(monkeypatch, tmp_path):
    inputs = []

    def create(model, input, system_instruction=None):
        inputs.append(input)
        assert system_instruction.startswith(kb_run.SYSTEM)
        return ok_reply("Use q: str | None = None, it defaults to None.")

    monkeypatch.setattr(main.client.interactions, "create", create)
    real_retrieve = main.retrieve
    out = kb_run.run(scenarios=["1-page"], repeats=1, strategy="token", embed=fake_embed, results_dir=tmp_path)
    assert main.retrieve is real_retrieve  # the built-in KB is back

    page = PAGES["tutorial-query-params.md"]
    other_pages = [p for name, p in PAGES.items() if name != page.name]
    pasted = [text for text in inputs if "Here is some documentation" in text]
    from_kb = [text for text in inputs if "Here is some documentation" not in text]
    assert len(pasted) == len(from_kb) == 5
    assert all(page.text.strip() in text for text in pasted)
    for text in from_kb:
        assert page.text.strip() not in text  # chunks, not the whole page
        assert not any(p.text.strip()[:200] in text for p in other_pages)

    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert all(r["ok"] for r in rows)
    assert all("retrieval_hit" in r for r in rows if r["condition"] == "kb")
    report = json.loads((out / "report.json").read_text())
    summary = report["summary"]["1-page"]
    assert summary["paste"]["requests"] == summary["kb"]["requests"] == 5
    assert summary["kb"]["total_tokens"] == 35  # ok_reply's usage
    assert (out / "report.md").read_text().startswith("# KB vs paste")


def test_summary_lists_answers_retrieval_cost():
    def row(question, condition, passed, total):
        return {"scenario": "s", "question": question, "condition": condition, "repeat": 0, "ok": True,
                "passed": passed, "total_tokens": total, "input_tokens_reported": total, "output_tokens": 1,
                "thought_tokens": 1, "latency_ms": 10, "retrieval_hit": passed if condition == "kb" else None}

    rows = [row("a", "paste", True, 1000), row("a", "kb", False, 300),
            row("b", "paste", True, 1000), row("b", "kb", True, 300)]
    summary = kb_run.summarize(rows)["s"]
    assert summary["kb_failed_where_paste_passed"] == ["a"]
    assert summary["kb"]["pass_rate"] == 0.5
    assert summary["kb"]["retrieval_hit_rate"] == 0.5
    assert summary["kb_vs_paste"]["total_tokens"] == pytest.approx(-0.7)

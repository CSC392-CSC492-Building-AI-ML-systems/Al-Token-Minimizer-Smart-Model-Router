import json
import os
from types import SimpleNamespace

import pytest

from comparison_benchmark.cases import CASES
import comparison_benchmark.run as benchmark_run
from comparison_benchmark.run import (
    _cache_savings,
    _compression_savings,
    _contains_expected_evidence,
    _net_comparison,
)


@pytest.mark.parametrize(
    ("raw", "compressed", "saved", "percent"),
    [
        (100, 75, 25, 25.0),
        (100, 110, -10, -10.0),
        (0, 0, 0, None),
    ],
)
def test_compression_savings_reports_input_token_delta(raw, compressed, saved, percent):
    result = _compression_savings(raw, compressed)

    assert result["input_tokens_uncompressed"] == raw
    assert result["input_tokens_compressed"] == compressed
    assert result["compression_input_tokens_saved"] == saved
    assert result["compression_input_savings_percent"] == percent


def test_save_report_writes_run_metadata_and_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark_run, "RESULTS_DIR", tmp_path)
    results = [{"case_id": "sample", "compression_input_tokens_saved": 12}]

    report_path = benchmark_run._save_report(
        results,
        "gemini-test",
        "semantic",
        {"kb_version": "v1"},
        0.04,
    )

    assert report_path.parent.parent == tmp_path
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["report_version"] == 6
    assert report["complete"] is True and report["error"] is report["failed_case"] is None
    assert report["model"] == "gemini-test"
    assert report["context_mode"] == "fixed"
    assert report["semantic_cache_distance_threshold"] == 0.04
    assert report["kb"] == {"version": "v1", "strategy": "semantic"}
    assert report["cases"] == results


def test_case_ids_are_unique_and_expected_evidence_is_in_the_kb():
    from kb.load import CORPUS_DIR, load_corpus

    case_ids = [case["id"] for case in CASES]
    corpus = "\n".join(page.text.casefold() for page in load_corpus(CORPUS_DIR))  # the benchmark's KB

    assert len(case_ids) == len(set(case_ids))
    for case in CASES:
        evidence = case["expected_evidence"]
        expected = (evidence,) if isinstance(evidence, str) else evidence
        assert all(item.casefold() in corpus for item in expected), case["id"]


def test_long_app_cases_put_the_question_before_compactable_code():
    from compressor.code import compress_code_blocks
    from comparison_benchmark.cases import LONG_APP

    long_cases = [case for case in CASES if case["id"].startswith("long-app")]
    assert len(long_cases) == 3
    for case in long_cases:
        for prompt in (case["question"], case["paraphrase"]):
            # KB retrieval embeds the whole prompt and the model reads only its first
            # 512 tokens (the semantic cache leaves code blocks out of what it embeds)
            assert prompt.index("?") < prompt.index("```python")
            assert LONG_APP in prompt
            assert len(compress_code_blocks(prompt)) < len(prompt)


@pytest.fixture(scope="module")
def real_lookup():
    """cache.semantic's lookup() itself: a fixture of a wider scope is made before
    conftest's autouse one swaps it for each test."""
    from cache import semantic

    return semantic.lookup


@pytest.fixture(scope="module")
def semantic_tokenizer():
    """The embedding model's tokenizer, which lookup() compares tokens with, when
    it's on this machine, or else one that splits words."""
    from cache import semantic

    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(semantic.EMBEDDING_MODEL, local_files_only=True)
    except (ImportError, OSError):
        return lambda text, **kwargs: {"input_ids": text.lower().split()}


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_a_paraphrase_hits_its_question_at_distance_0(monkeypatch, real_lookup, semantic_tokenizer, case):
    # A paraphrase passes every check of cache.semantic's lookup() but the distance: it has the
    # question's scope (the same code, numbers and operators, among other things) and no other
    # check turns it away (two words trading places around another, say). Otherwise it misses at
    # any threshold, so its case would check those rules and not how close its wording is. The
    # system prompt, and in fixed mode the chunks, are the question's too
    from cache import semantic
    from compressor.pipeline import Chunk, Prompt

    chunks = (Chunk("A passage the question retrieved.", "page.md#1"),)
    question = Prompt(case["question"], case["system"], chunks)
    paraphrase = Prompt(case["paraphrase"], case["system"], chunks)
    scope = semantic._scope(question, "model")
    assert semantic._scope(paraphrase, "model") == scope

    stored = [{"prompt": question.text, "response": "the answer", "vector_distance": "0"}]  # as close as can be
    cache = SimpleNamespace(check=lambda filter_expression, **query: stored if scope in str(filter_expression) else [])
    monkeypatch.setattr(semantic, "_cache", cache)
    vectorizer = SimpleNamespace(_client=SimpleNamespace(tokenizer=semantic_tokenizer))  # what _tokens() reads
    monkeypatch.setattr(semantic, "_vectorizer", vectorizer)
    monkeypatch.setattr(semantic, "_retry_at", 0.0)
    assert not semantic._too_long(semantic._question(question))  # store() keeps it

    assert real_lookup(paraphrase, "model") == "the answer"


@pytest.mark.parametrize("context_mode", ["fixed", "per-question"])
@pytest.mark.parametrize(
    ("answer_text", "answer_matches"),
    [("answer proof", True), ("a correct paraphrase", False)],
)
def test_context_modes_record_paraphrase_context_and_allow_semantic_miss(
    monkeypatch, context_mode, answer_text, answer_matches
):
    import kb.retrieve

    retrieved_questions = []
    direct_contexts = []
    proxy_responses = iter(
        [
            {
                "text": answer_text,
                "request_id": "generated",
                "cache_status": "refresh",
            },
            {
                "text": answer_text,
                "request_id": "exact",
                "cache_status": "hit",
                "cache_hit": "exact",
            },
            {
                "text": answer_text,
                "request_id": "semantic",
                "cache_status": "miss",
                "cache_hit": None,
            },
        ]
    )
    proxy_telemetry = {
        "generated": {
            "input_tokens_raw": 10,
            "input_tokens_compressed": 8,
            "input_tokens_reported": 8,
            "output_tokens": 2,
            "thought_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 10,
        },
        "exact": {
            "input_tokens_reported": 0,
            "output_tokens": 0,
            "thought_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 0,
        },
        "semantic": {
            "input_tokens_reported": 13,
            "output_tokens": 2,
            "thought_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 15,
        },
    }

    benchmark_index = ({"chunks": []}, "vectors")  # setup_kb's

    def retrieve(question, k, strategy, index=None):
        assert index is benchmark_index
        retrieved_questions.append(question)
        return [{"id": question, "text": "retrieval proof; answer proof"}]

    def direct_answer(client, model, question, system, context, system_instruction=None, case_id=None):
        direct_contexts.append(
            (question, tuple(chunk.source for chunk in context), system_instruction, case_id)
        )
        return {
            "text": answer_text,
            "usage": {
                "input_tokens": 10,
                "output_tokens": 2,
                "thought_tokens": 0,
                "cached_tokens": 0,
                "total_tokens": 12,
            },
        }

    monkeypatch.setattr(kb.retrieve, "retrieve", retrieve)
    monkeypatch.setattr(
        benchmark_run, "_direct_answer", direct_answer
    )
    main = SimpleNamespace(
        KB_TOP_K=1,
        DEFAULT_SOFT_OUTPUT_LIMIT=32,
        length_hint=lambda limit: f"limit {limit}",
        retrieve=retrieve,
        db=SimpleNamespace(
            fetch_requests=lambda request_id: [proxy_telemetry[request_id]]
        ),
    )

    def proxy_request(client, case, question, strategy, cache_mode, retrieved=None):
        main.retrieve(question, main.KB_TOP_K, strategy)
        return next(proxy_responses)

    monkeypatch.setattr(benchmark_run, "_proxy_request", proxy_request)
    case = {
        "id": "sample",
        "question": "original question",
        "paraphrase": "similar question",
        "expected_evidence": "retrieval proof",
        "expected_answer_evidence": "answer proof",
        "system": "Use context.",
        "compression_stages": [],
    }

    result = benchmark_run.run_case(
        case,
        object(),
        "model",
        "semantic",
        {"kb_version": "v1"},
        object(),
        main,
        context_mode=context_mode,
        index=benchmark_index,
    )

    if context_mode == "per-question":
        assert retrieved_questions == [
            "original question",
            "similar question",
            "original question",
            "original question",
            "similar question",
        ]
        paraphrase_source = "similar question"
    else:
        assert retrieved_questions == ["original question"]
        paraphrase_source = "original question"
    # each direct call names the case, for the message of a reply Gemini didn't finish
    assert direct_contexts == [
        ("original question", ("original question",), "Use context.\n\nlimit 32", "sample"),
        ("original question", ("original question",), "Use context.\n\nlimit 32", "sample"),
        ("similar question", (paraphrase_source,), "Use context.\n\nlimit 32", "sample"),
    ]
    assert result["passage_ids"] == ["original question"]
    assert result["paraphrase_passage_ids"] == [paraphrase_source]
    assert result["exact_cache_hit"] is True
    assert result["semantic_cache_hit"] is False
    assert result["semantic_cache_status"] == "miss"
    assert result["context_mode"] == context_mode
    assert result["expected_retrieval_evidence"] == "retrieval proof"
    assert result["expected_answer_evidence"] == "answer proof"
    assert all(result["answer_checks"].values()) is answer_matches
    assert result["net_comparison"]["baseline_request_count"] == 3
    assert result["net_comparison"]["proxy_request_count"] == 3
    assert result["net_comparison"]["baseline_usage"]["total_tokens"] == 36
    assert result["net_comparison"]["proxy_upstream_usage"]["total_tokens"] == 25
    assert result["net_comparison"]["net_tokens_saved"] == 11
    assert result["net_comparison"]["net_savings_percent"] == pytest.approx(11 / 36 * 100)


def test_cache_savings_estimates_each_hit_from_reference_usage():
    telemetry = {
        "input_tokens_reported": 100,
        "output_tokens": 20,
        "thought_tokens": 10,
        "total_tokens": 130,
    }

    result = _cache_savings(telemetry, exact_hit=True, semantic_hit=True)

    assert result["exact_cache_potential_tokens_saved"] == 130
    assert result["semantic_cache_potential_tokens_saved"] == 130
    assert result["cache_potential_tokens_saved_total"] == 260
    assert result["cache_savings_reference_usage"]["total_tokens"] == 130


def test_cache_savings_is_unknown_if_reference_usage_is_missing():
    telemetry = {
        "input_tokens_reported": None,
        "output_tokens": None,
        "thought_tokens": None,
        "total_tokens": None,
    }

    result = _cache_savings(telemetry, exact_hit=True, semantic_hit=True)

    assert result["exact_cache_potential_tokens_saved"] is None
    assert result["semantic_cache_potential_tokens_saved"] is None
    assert result["cache_potential_tokens_saved_total"] is None


def test_net_comparison_sums_matched_usage_and_reports_token_delta():
    usage = {
        "input_tokens": 10,
        "output_tokens": 2,
        "thought_tokens": 0,
        "cached_tokens": 0,
        "total_tokens": 12,
    }
    cached = {**usage, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    result = _net_comparison([usage, usage, usage], [usage, cached, usage])

    assert result["baseline_usage"]["total_tokens"] == 36
    assert result["proxy_upstream_usage"]["total_tokens"] == 24
    assert result["tokens_saved_by_type"]["total_tokens"] == 12
    assert result["net_tokens_saved"] == 12
    assert result["net_savings_percent"] == pytest.approx(100 / 3)


def test_net_comparison_keeps_savings_unknown_when_usage_is_missing():
    complete = {
        "input_tokens": 10,
        "output_tokens": 2,
        "thought_tokens": 0,
        "cached_tokens": 0,
        "total_tokens": 12,
    }
    incomplete = {**complete, "total_tokens": None}

    result = _net_comparison([complete, complete], [complete, incomplete])

    assert result["net_tokens_saved"] is None
    assert result["net_savings_percent"] is None


@pytest.mark.parametrize(
    ("answer", "evidence", "matches"),
    [
        ("Run `fastapi dev`; open /docs and /redoc.", ["fastapi dev", "/docs", "/redoc"], True),
        ("Open /docs.", ["/docs", "/redoc"], False),
        ("Open /DOCS.", "/docs", True),
    ],
)
def test_expected_evidence_accepts_one_or_multiple_requirements(answer, evidence, matches):
    assert _contains_expected_evidence(answer, evidence) is matches


def test_a_failed_case_keeps_the_report_of_the_cases_before_it(tmp_path, monkeypatch):
    # the real _run_cases, with the proxy app but no Gemini, Redis or KB
    import dotenv

    os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")  # main.py needs one at import
    import main
    from cache import semantic
    from comparison_benchmark.setup import FREE_GEMINI_MODEL

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)  # not the developer's .env
    monkeypatch.setattr(benchmark_run, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(benchmark_run, "setup_gemini", lambda: (object(), FREE_GEMINI_MODEL))
    monkeypatch.setattr(benchmark_run, "setup_kb", lambda: ({"strategy": "semantic", "kb_version": "v1"}, None))
    monkeypatch.setattr(main, "MODEL", FREE_GEMINI_MODEL)
    monkeypatch.setattr(main, "SEMANTIC_CACHE_ENABLED", True)

    def run_case(case, *args, **kwargs):
        if case["id"] == CASES[1]["id"]:
            raise RuntimeError("Proxy request failed with HTTP 429")
        return {"case_id": case["id"]}

    monkeypatch.setattr(benchmark_run, "run_case", run_case)

    with pytest.raises(RuntimeError, match="HTTP 429"):
        benchmark_run.run()

    [path] = tmp_path.glob("*/report.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["complete"] is False
    assert report["cases"] == [{"case_id": CASES[0]["id"]}]  # paid for already
    assert report["failed_case"] == CASES[1]["id"]
    assert report["error"] == "RuntimeError: Proxy request failed with HTTP 429"
    assert report["semantic_cache_distance_threshold"] == semantic.DEFAULT_DISTANCE_THRESHOLD


@pytest.mark.parametrize("error", ["ConnectionError", "TimeoutError"], ids=["refused", "no answer"])
def test_a_redis_that_cant_be_used_stops_the_run_before_any_case(tmp_path, monkeypatch, error):
    # a Redis that takes the connection but never answers raises TimeoutError, which isn't a
    # ConnectionError: the run stopped with a traceback instead of saying what it needs
    import dotenv
    import redis.exceptions

    os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")  # main.py needs one at import
    import main
    from cache import semantic
    from comparison_benchmark.setup import FREE_GEMINI_MODEL

    def warm_up():
        raise getattr(redis.exceptions, error)("Redis at 127.0.0.1:6379")

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)  # not the developer's .env
    monkeypatch.setattr(benchmark_run, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(benchmark_run, "setup_gemini", lambda: (object(), FREE_GEMINI_MODEL))
    monkeypatch.setattr(benchmark_run, "setup_kb", lambda: ({"strategy": "semantic", "kb_version": "v1"}, None))
    monkeypatch.setattr(main, "MODEL", FREE_GEMINI_MODEL)
    monkeypatch.setattr(main, "SEMANTIC_CACHE_ENABLED", True)
    monkeypatch.setattr(semantic, "warm_up", warm_up)
    monkeypatch.setattr(benchmark_run, "run_case", lambda *args, **kwargs: pytest.fail("a case ran"))

    with pytest.raises(RuntimeError, match="needs Redis Stack"):
        benchmark_run.run()


def test_the_cases_run_at_the_semantic_caches_default_threshold(tmp_path, monkeypatch):
    # the proxy's as shipped, not .env's, so reports from different machines compare. It was
    # pinned to 0.1, which stayed when the default became 0.04
    import dotenv

    os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")  # main.py needs one at import
    import main
    from cache import semantic
    from comparison_benchmark.setup import FREE_GEMINI_MODEL

    monkeypatch.setenv("SEMANTIC_CACHE_DISTANCE_THRESHOLD", "0.3")  # from .env or the shell
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)  # not the developer's .env
    monkeypatch.setattr(benchmark_run, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(benchmark_run, "setup_gemini", lambda: (object(), FREE_GEMINI_MODEL))
    monkeypatch.setattr(benchmark_run, "setup_kb", lambda: ({"strategy": "semantic", "kb_version": "v1"}, None))
    monkeypatch.setattr(main, "MODEL", FREE_GEMINI_MODEL)
    monkeypatch.setattr(main, "SEMANTIC_CACHE_ENABLED", True)
    made_with, ran_at = [], []
    # warm_up makes the semantic cache, with the threshold it reads then
    monkeypatch.setattr(semantic, "warm_up", lambda: made_with.append(semantic._distance_threshold()))

    def run_case(case, *args, **kwargs):
        ran_at.append(semantic._distance_threshold())
        return {"case_id": case["id"]}

    monkeypatch.setattr(benchmark_run, "run_case", run_case)

    benchmark_run.run()

    default = semantic.DEFAULT_DISTANCE_THRESHOLD
    assert set(made_with) == {default}  # (the proxy's startup calls warm_up too)
    assert ran_at == [default] * len(CASES)
    assert os.environ["SEMANTIC_CACHE_DISTANCE_THRESHOLD"] == "0.3"  # as it was before the run
    [path] = tmp_path.glob("*/report.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["semantic_cache_distance_threshold"] == default


def test_the_benchmark_kb_is_the_base_pages_only(monkeypatch, tmp_path):
    # a page added through /kb would change the passages and kb_version from machine to machine
    from comparison_benchmark import setup
    from kb import embed, load, retrieve
    from tests.test_kb_manage import FakeModel

    base, user, shared = tmp_path / "corpus", tmp_path / "user_corpus", tmp_path / "index"
    base.mkdir()
    user.mkdir()
    (base / "builtin.md").write_text("# Built in\n\nQuery parameters come after the question mark.", encoding="utf-8")
    (user / "mine.md").write_text("# Mine\n\nOur React app on port 3000 can't reach the API.", encoding="utf-8")
    monkeypatch.setattr(load, "CORPUS_DIR", base)
    monkeypatch.setattr(load, "USER_CORPUS_DIR", user)
    monkeypatch.setattr(embed, "INDEX_DIR", shared)
    monkeypatch.setattr(retrieve, "INDEX_DIR", shared)
    monkeypatch.setattr(retrieve, "_indexes", {})
    monkeypatch.setattr(embed, "get_model", FakeModel)
    monkeypatch.setattr(retrieve, "get_model", FakeModel)
    monkeypatch.setattr(setup, "INDEX_DIR", tmp_path / "benchmark-index", raising=False)

    metadata, vectors = setup.setup_kb("token")

    assert {chunk["page"] for chunk in metadata["chunks"]} == {"builtin.md"}
    assert metadata["kb_version"] == load.kb_version(load.load_corpus(base))
    assert len(vectors) == len(metadata["chunks"])
    # in the benchmark's own folder: the server's index is left as it is
    assert (tmp_path / "benchmark-index" / "token" / "index.json").is_file()
    assert not shared.exists()
    # and it's used again while the base pages are the same
    monkeypatch.setattr(embed, "build_index", lambda *args: pytest.fail("built again"))
    assert setup.setup_kb("token")[0] == metadata


def before_main(monkeypatch):
    """For calling setup_gemini as run() does: before main is imported, and without the developer's .env."""
    import sys

    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.delitem(sys.modules, "main", raising=False)
    # setup_gemini sets GEMINI_MODEL. setenv takes it out again after when it wasn't set, which
    # delenv doesn't, so the benchmark's model would reach a main imported by a later test
    monkeypatch.setenv("GEMINI_MODEL", "set by setup_gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-tests")


@pytest.mark.parametrize(("setting", "seconds"), [(None, 120), ("30", 30)])
def test_direct_calls_time_out_after_gemini_timeout_seconds(monkeypatch, setting, seconds):
    # as main.client's do: without a timeout a call on a dead connection (e.g. after the
    # computer slept) waits forever, and the run with it
    import httpx

    from comparison_benchmark import setup

    before_main(monkeypatch)
    if setting is None:
        monkeypatch.delenv("GEMINI_TIMEOUT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", setting)
    timeouts = []

    def handle_request(transport, request):
        timeouts.append(request.extensions["timeout"])
        return httpx.Response(200, json={
            "id": "v1", "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "answer"}]}],
        })

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    client, model = setup.setup_gemini()

    assert benchmark_run._direct_answer(client, model, "question?", None, ())["text"] == "answer"
    assert timeouts == [dict.fromkeys(("connect", "read", "write", "pool"), seconds)]


def test_only_the_benchmark_tries_a_direct_call_again(monkeypatch):
    # The SDK doesn't try them again itself, as with main.client. It would send a
    # call that got a 408, 409, 429 or 5xx up to 3 more times, a second or two
    # apart, so each of the benchmark's tries was up to 4 calls, 16 in all for an
    # overloaded model
    import httpx

    from comparison_benchmark import setup

    before_main(monkeypatch)
    waits = []
    monkeypatch.setattr(benchmark_run.time, "sleep", waits.append)  # the SDK's waits too
    sent = []

    def handle_request(transport, request):
        sent.append(request.url.path)
        error = {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}}
        return httpx.Response(503, json=error)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    client, model = setup.setup_gemini()

    with pytest.raises(Exception) as raised:
        benchmark_run._direct_answer(client, model, "question?", None, ())
    assert raised.value.status_code == 503
    assert len(sent) == 1 + len(benchmark_run.RETRY_WAITS)
    assert waits == list(benchmark_run.RETRY_WAITS)


@pytest.mark.parametrize("value", ["0", "9", "nan", "86401", "1e10", "inf"])
def test_direct_calls_refuse_the_timeouts_main_refuses(monkeypatch, value):
    # Gemini refuses a deadline under 10s, NaN or infinity can't be made milliseconds,
    # and a socket can't wait as long as 1e10 seconds
    from comparison_benchmark import setup

    before_main(monkeypatch)
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", value)

    with pytest.raises(ValueError, match="must be from 10 to 86400 seconds"):
        setup.setup_gemini()


def test_direct_calls_check_the_timeout_as_main_does():
    # setup.py has its own copy of the bounds, as main can't be imported before setup_gemini
    import main
    from comparison_benchmark import setup

    assert (setup.MIN_TIMEOUT_SECONDS, setup.MAX_TIMEOUT_SECONDS) == (main.MIN_TIMEOUT_SECONDS, main.MAX_TIMEOUT_SECONDS)


class RateLimited(Exception):
    status_code = 429


def test_a_rate_limited_direct_call_is_tried_again_after_a_wait(monkeypatch):
    waits = []
    monkeypatch.setattr(benchmark_run.time, "sleep", waits.append)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) < 3:
            raise RateLimited("slow down")
        return SimpleNamespace(status="completed", output_text="answer", usage=None)

    client = SimpleNamespace(interactions=SimpleNamespace(create=create))

    assert benchmark_run._direct_answer(client, "model", "question?", None, ())["text"] == "answer"
    assert len(calls) == 3
    assert waits == list(benchmark_run.RETRY_WAITS[:2])


def test_a_rate_limited_proxy_request_is_tried_again_after_a_wait(monkeypatch):
    waits = []
    monkeypatch.setattr(benchmark_run.time, "sleep", waits.append)
    answers = iter([
        SimpleNamespace(status_code=429, json=lambda: {"detail": {"status": "upstream_error"}}),
        SimpleNamespace(status_code=200, json=lambda: {"text": "answer", "request_id": "r1"}),
    ])
    proxy = SimpleNamespace(post=lambda path, json: next(answers))
    case = {"system": None, "compression_stages": []}

    assert benchmark_run._proxy_request(proxy, case, "question?", "semantic", "use")["text"] == "answer"
    assert waits == [benchmark_run.RETRY_WAITS[0]]


def test_errors_that_arent_temporary_arent_tried_again(monkeypatch):
    monkeypatch.setattr(benchmark_run.time, "sleep", lambda seconds: pytest.fail("waited"))
    answers = iter([SimpleNamespace(status_code=422, json=lambda: {"detail": []})])
    proxy = SimpleNamespace(post=lambda path, json: next(answers))
    case = {"system": None, "compression_stages": []}

    with pytest.raises(RuntimeError, match="HTTP 422"):
        benchmark_run._proxy_request(proxy, case, "question?", "semantic", "use")


def test_rate_limits_that_dont_end_fail_after_the_last_wait(monkeypatch):
    waits = []
    monkeypatch.setattr(benchmark_run.time, "sleep", waits.append)

    def create(**kwargs):
        raise RateLimited("quota used up for the day")

    client = SimpleNamespace(interactions=SimpleNamespace(create=create))

    with pytest.raises(RateLimited):
        benchmark_run._direct_answer(client, "model", "question?", None, ())
    assert waits == list(benchmark_run.RETRY_WAITS)


def test_a_blank_proxy_answer_stops_the_case_before_the_cache_requests(monkeypatch):
    import kb.retrieve

    def retrieve(question, k, strategy, index=None):
        return [{"id": "page#0", "text": "retrieval proof"}]

    monkeypatch.setattr(kb.retrieve, "retrieve", retrieve)
    monkeypatch.setattr(benchmark_run, "_direct_answer", lambda *args, **kwargs: {"text": "a", "usage": {}})
    sent = []

    def proxy_request(client, case, question, strategy, cache_mode, retrieved=None):
        sent.append(cache_mode)
        return {"text": "  ", "request_id": "generated", "cache_status": "refresh", "cache_hit": None}

    monkeypatch.setattr(benchmark_run, "_proxy_request", proxy_request)
    main = SimpleNamespace(KB_TOP_K=1, DEFAULT_SOFT_OUTPUT_LIMIT=None, retrieve=retrieve)
    case = {"id": "sample", "question": "q?", "paraphrase": "p?", "expected_evidence": "retrieval proof",
            "system": "Use context.", "compression_stages": []}

    with pytest.raises(RuntimeError, match="blank"):
        benchmark_run.run_case(case, object(), "model", "semantic", {"kb_version": "v1"}, object(), main)
    assert sent == ["refresh"]  # the exact and semantic requests would only fail after it


def reply(text, status="completed"):
    return SimpleNamespace(
        id="v1", status=status, model="model", output_text=text, errors=None,
        usage=SimpleNamespace(total_input_tokens=10, total_output_tokens=5, total_thought_tokens=0,
                              total_cached_tokens=0, total_tokens=15),
    )


SAMPLE_CASE = {"id": "sample", "question": "original question?", "paraphrase": "similar question?",
               "expected_evidence": "retrieval proof", "system": "Use context.", "compression_stages": []}
DIRECT_CLIENT = SimpleNamespace(interactions=SimpleNamespace(create=lambda **kwargs: reply("retrieval proof")))


@pytest.fixture
def proxy(monkeypatch, tmp_path):
    """The real app for run_case, on a temp db, with token counts and the KB faked.
    Tests fake its Gemini calls (main.client.interactions.create)."""
    os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")  # main.py needs one at import
    import db
    import kb.retrieve
    import main
    from fastapi.testclient import TestClient
    from response_cache import ResponseCache

    monkeypatch.setenv("TELEMETRY_DB_PATH", str(tmp_path / "telemetry.db"))
    db.init_db()
    monkeypatch.setattr(main, "response_cache", ResponseCache())
    monkeypatch.setattr(main.model_package.tokenizer, "count", lambda text: len(text.split()))
    monkeypatch.setattr(kb.retrieve, "retrieve",
                        lambda question, k, strategy, index=None: [{"id": "page.md#0", "text": "retrieval proof"}])
    monkeypatch.setattr(benchmark_run.time, "sleep", lambda seconds: None)
    with TestClient(main.app, raise_server_exceptions=False) as client:
        yield client, main


def test_the_retrieval_check_still_sees_what_the_try_that_answered_retrieved(proxy, monkeypatch):
    # the paraphrase's first try gets a 429, and the try that answers retrieves another chunk
    import kb.retrieve

    client, main = proxy
    calls = []

    def retrieve(question, k, strategy, index=None):
        after_the_429 = len(calls) >= 2
        return [{"id": "other.md#0" if after_the_429 else "page.md#0", "text": "retrieval proof"}]

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise RateLimited("slow down")
        return reply("retrieval proof")

    monkeypatch.setattr(kb.retrieve, "retrieve", retrieve)
    monkeypatch.setattr(main.client.interactions, "create", create)

    # one chunk per request, the paraphrase's from the try that answered and not the one before it
    with pytest.raises(AssertionError, match=r"differed .*: \['page.md#0', 'page.md#0', 'other.md#0'\] != "):
        benchmark_run.run_case(
            SAMPLE_CASE, DIRECT_CLIENT, main.MODEL, "semantic", {"kb_version": "v1"}, client, main, "per-question"
        )
    assert len(calls) == 3  # the 429 and two answers


@pytest.mark.parametrize("context_mode", benchmark_run.CONTEXT_MODES)
@pytest.mark.parametrize("limited_call", [1, 2])  # the first answer's, or the paraphrase's
def test_a_proxy_request_tried_again_is_checked_on_what_the_try_that_answered_retrieved(
    proxy, monkeypatch, context_mode, limited_call
):
    # the proxy retrieves before it calls Gemini, so the try that got the 429 had retrieved too
    client, main = proxy
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == limited_call:
            raise RateLimited("slow down")
        return reply("retrieval proof")

    monkeypatch.setattr(main.client.interactions, "create", create)

    result = benchmark_run.run_case(
        SAMPLE_CASE, DIRECT_CLIENT, main.MODEL, "semantic", {"kb_version": "v1"}, client, main, context_mode
    )

    assert result["exact_cache_hit"] is True
    assert result["proxy_output"] == "retrieval proof"
    assert len(calls) == 3  # the 429 and two answers (the tests have no semantic cache)


@pytest.mark.parametrize("status", ["incomplete", "failed"])
def test_an_unfinished_proxy_answer_stops_the_case_before_the_cache_requests(proxy, monkeypatch, status):
    # the proxy fails an answer Gemini didn't finish with a 502, as it isn't cached and the exact
    # repeat would only fail as a miss; like any 502 it's tried again, then the case stops with it
    client, main = proxy
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return reply("a partial retrieval proof", status)

    monkeypatch.setattr(main.client.interactions, "create", create)

    with pytest.raises(benchmark_run.ProxyError, match="HTTP 502: .*'status': 'not_completed'"):
        benchmark_run.run_case(
            SAMPLE_CASE, DIRECT_CLIENT, main.MODEL, "semantic", {"kb_version": "v1"}, client, main
        )
    assert len(calls) == 1 + len(benchmark_run.RETRY_WAITS)  # the first answer's tries, no cache requests


PARTIAL_USAGE = {"total_input_tokens": 10, "total_output_tokens": 2, "total_thought_tokens": 0,
                 "total_cached_tokens": 0, "total_tokens": 12}


@pytest.mark.parametrize("partial", [
    SimpleNamespace(id="v1", status="incomplete", output_text="retrieval pro", errors=None,
                    usage=SimpleNamespace(**PARTIAL_USAGE)),
    # the plain dict the SDK hands back for a reply that doesn't match its schema, e.g. one without a status
    {"id": "v1", "status": "incomplete", "output_text": "retrieval pro", "usage": PARTIAL_USAGE},
    {"id": "v1", "output_text": "retrieval pro", "usage": PARTIAL_USAGE},
], ids=["incomplete", "incomplete-dict", "no-status-dict"])
def test_an_unfinished_direct_answer_is_tried_again_and_isnt_the_baseline(proxy, monkeypatch, partial):
    # as the proxy's is, which POST /ask fails with a 502 not_completed. It was kept as the case's
    # baseline: its partial text scored by answer_checks and its usage counted
    client, main = proxy
    waits = []
    monkeypatch.setattr(benchmark_run.time, "sleep", waits.append)
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: reply("retrieval proof"))
    direct_replies = iter([partial] + [reply("retrieval proof")] * 3)
    direct = SimpleNamespace(interactions=SimpleNamespace(create=lambda **kwargs: next(direct_replies)))

    result = benchmark_run.run_case(SAMPLE_CASE, direct, main.MODEL, "semantic", {"kb_version": "v1"}, client, main)

    assert result["baseline_output"] == "retrieval proof"
    assert result["answer_checks"]["direct"] is True
    assert result["net_comparison"]["baseline_usage"]["total_tokens"] == 3 * 15  # not the partial one's 12
    assert waits == [benchmark_run.RETRY_WAITS[0]]
    assert next(direct_replies, None) is None  # a try for each answer, and one more for the first


def test_a_completed_direct_answer_given_as_a_dict_is_the_baseline(proxy, monkeypatch):
    # the plain dict the SDK hands back for a reply that doesn't match its schema, e.g. one with a
    # token count that isn't a number. A completed one is still the baseline, with its usage
    client, main = proxy
    monkeypatch.setattr(benchmark_run.time, "sleep", lambda seconds: pytest.fail("waited"))
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: reply("retrieval proof"))
    answer = reply("retrieval proof")
    direct_calls = []

    def create(**kwargs):
        direct_calls.append(kwargs)
        return {**vars(answer), "usage": vars(answer.usage)}

    direct = SimpleNamespace(interactions=SimpleNamespace(create=create))

    result = benchmark_run.run_case(SAMPLE_CASE, direct, main.MODEL, "semantic", {"kb_version": "v1"}, client, main)

    assert result["baseline_output"] == "retrieval proof"
    assert result["net_comparison"]["baseline_usage"]["total_tokens"] == 3 * 15
    assert len(direct_calls) == 3  # a try for each answer


@pytest.mark.parametrize("as_dict", [False, True], ids=["typed", "dict"])
def test_a_completed_direct_answer_with_an_empty_error_list_is_the_baseline(proxy, monkeypatch, as_dict):
    # "errors": [] lists no errors, as gemini_parse.fill_from_interaction reads it for the proxy
    client, main = proxy
    monkeypatch.setattr(benchmark_run.time, "sleep", lambda seconds: pytest.fail("waited"))
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: reply("retrieval proof"))
    direct_calls = []

    def create(**kwargs):
        direct_calls.append(kwargs)
        answer = reply("retrieval proof")
        answer.errors = []
        return {**vars(answer), "usage": vars(answer.usage)} if as_dict else answer

    direct = SimpleNamespace(interactions=SimpleNamespace(create=create))

    result = benchmark_run.run_case(SAMPLE_CASE, direct, main.MODEL, "semantic", {"kb_version": "v1"}, client, main)

    assert result["baseline_output"] == "retrieval proof"
    assert result["net_comparison"]["baseline_usage"]["total_tokens"] == 3 * 15
    assert len(direct_calls) == 3  # a try for each answer


def test_a_direct_answer_that_never_finishes_stops_the_run_and_keeps_the_cases_before_it(tmp_path, monkeypatch):
    # the real run(), _run_cases and run_case, with the proxy app but no Gemini, Redis or KB
    import dotenv
    import kb.retrieve

    os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")  # main.py needs one at import
    import main
    from comparison_benchmark.setup import FREE_GEMINI_MODEL

    direct_calls, proxy_calls, waits = [], [], []

    def direct_create(**kwargs):
        direct_calls.append(kwargs)
        return reply("retrieval proof", "completed" if len(direct_calls) <= 3 else "incomplete")  # the first case's

    def proxy_create(**kwargs):
        proxy_calls.append(kwargs)
        return reply("retrieval proof")

    direct = SimpleNamespace(interactions=SimpleNamespace(create=direct_create))
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)  # not the developer's .env
    monkeypatch.setattr(benchmark_run, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(benchmark_run, "CASES", [{**SAMPLE_CASE, "id": "first"}, {**SAMPLE_CASE, "id": "second"}])
    monkeypatch.setattr(benchmark_run, "setup_gemini", lambda: (direct, FREE_GEMINI_MODEL))
    monkeypatch.setattr(benchmark_run, "setup_kb", lambda: ({"strategy": "semantic", "kb_version": "v1"}, None))
    monkeypatch.setattr(benchmark_run.time, "sleep", waits.append)
    monkeypatch.setattr(main, "MODEL", FREE_GEMINI_MODEL)
    monkeypatch.setattr(main, "SEMANTIC_CACHE_ENABLED", True)
    monkeypatch.setattr(main.model_package.tokenizer, "count", lambda text: len(text.split()))
    monkeypatch.setattr(main.client.interactions, "create", proxy_create)
    monkeypatch.setattr(kb.retrieve, "retrieve",
                        lambda question, k, strategy, index=None: [{"id": "page.md#0", "text": "retrieval proof"}])

    with pytest.raises(RuntimeError, match=r"didn't finish the direct answer for case 'second' \(status 'incomplete'\)"):
        benchmark_run.run()

    [path] = tmp_path.glob("*/report.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["complete"] is False
    assert [case["case_id"] for case in report["cases"]] == ["first"]  # paid for already
    assert report["failed_case"] == "second"
    assert report["error"] == (
        "UnfinishedReply: Gemini didn't finish the direct answer for case 'second' (status 'incomplete')"
    )
    assert len(direct_calls) == 3 + 1 + len(benchmark_run.RETRY_WAITS)  # the first case's, then the second's tries
    assert waits == list(benchmark_run.RETRY_WAITS)
    assert len(proxy_calls) == 2  # the first case's answer and paraphrase (the tests have no semantic cache)


@pytest.mark.parametrize("as_dict", [False, True], ids=["typed", "dict"])
def test_a_direct_answer_that_lists_errors_isnt_finished(proxy, monkeypatch, as_dict):
    # though its status is "completed", as the proxy has it (gemini_parse.fill_from_interaction).
    # The message has neither the text nor the error, which can echo the prompt
    client, main = proxy
    direct_calls, proxy_calls = [], []
    error = {"code": "FAKE", "message": "fake failure echoing: original question?"}

    def create(**kwargs):
        direct_calls.append(kwargs)
        answer = reply("retrieval proof")
        if as_dict:
            return {**vars(answer), "usage": vars(answer.usage), "errors": [error]}
        answer.errors = [SimpleNamespace(**error)]
        return answer

    def proxy_create(**kwargs):
        proxy_calls.append(kwargs)
        return reply("retrieval proof")

    monkeypatch.setattr(main.client.interactions, "create", proxy_create)
    direct = SimpleNamespace(interactions=SimpleNamespace(create=create))

    with pytest.raises(RuntimeError) as raised:
        benchmark_run.run_case(SAMPLE_CASE, direct, main.MODEL, "semantic", {"kb_version": "v1"}, client, main)
    assert str(raised.value) == (
        "Gemini didn't finish the direct answer for case 'sample' (status 'completed', with errors)"
    )
    assert len(direct_calls) == 1 + len(benchmark_run.RETRY_WAITS)  # the first answer's tries
    assert proxy_calls == []

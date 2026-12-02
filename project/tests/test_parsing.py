"""Check /ask saves a proper db row for good replies and for failures.

Gemini is faked (the good reply copies the shape of a real gemini-3.5-flash
response), so no real API calls are made. Uses a temp db.

Run from the project folder:
    uv run --with pytest pytest tests/test_parsing.py -v
"""

import importlib.util
import json
import math
import multiprocessing
import os
import sys
from types import SimpleNamespace

import dotenv
import httpx
import pytest
from uvicorn.config import STARTUP_FAILURE as UVICORN_STARTUP_FAILURE

os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")  # main.py needs one at import

from fastapi.testclient import TestClient  # noqa: E402
from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

import ask  # noqa: E402
import db  # noqa: E402
import gemini_parse  # noqa: E402
import log_setup  # noqa: E402
import main  # noqa: E402
from response_cache import ResponseCache  # noqa: E402


@pytest.fixture(autouse=True)
def temp_db(monkeypatch, tmp_path):
    monkeypatch.setenv("TELEMETRY_DB_PATH", str(tmp_path / "test.db"))
    db.init_db()


@pytest.fixture(autouse=True)
def fake_token_counter(monkeypatch):
    monkeypatch.setattr(main.model_package.tokenizer, "count", lambda text: len(text.split()))


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


def real_shaped_reply(**overrides):
    reply = SimpleNamespace(
        id="v1_abc",
        model="gemini-3.5-flash",
        status="completed",
        errors=None,
        output_text="Hi, nice to meet you.",
        usage=SimpleNamespace(
            total_input_tokens=7,
            total_output_tokens=7,
            total_thought_tokens=387,
            total_cached_tokens=0,
            total_tokens=401,
        ),
    )
    for key, value in overrides.items():
        setattr(reply, key, value)
    return reply


def fake_gemini(monkeypatch, reply=None, error=None):
    def create(model, input, system_instruction=None):
        if error:
            raise error
        return reply

    monkeypatch.setattr(main.client.interactions, "create", create)


def ask_and_get_row(client):
    client.get("/ask", params={"prompt": "hello"})
    [row] = db.fetch_requests()
    return row


def test_good_reply_saves_a_full_row(monkeypatch, client):
    fake_gemini(monkeypatch, reply=real_shaped_reply())

    response = client.get("/ask", params={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.json() == {"text": "Hi, nice to meet you."}
    assert row["status"] == db.STATUS_OK
    assert row["endpoint"] == "/ask"
    assert row["model"] == main.MODEL
    assert row["interaction_id"] == "v1_abc"
    assert row["input_tokens_reported"] == 7
    assert row["output_tokens"] == 7
    assert row["thought_tokens"] == 387
    assert row["cached_tokens"] == 0
    assert row["total_tokens"] == 401
    assert row["latency_upstream_ms"] is not None
    assert row["latency_total_ms"] >= row["latency_upstream_ms"]
    assert row["error_type"] is None and row["http_status"] is None


def test_prompt_and_reply_text_are_not_stored(monkeypatch, client):
    fake_gemini(monkeypatch, reply=real_shaped_reply())
    row = ask_and_get_row(client)
    stored = " ".join(str(v) for v in row.values())
    assert "hello" not in stored
    assert "nice to meet you" not in stored


def test_missing_usage_does_not_break_the_row(monkeypatch, client):
    fake_gemini(monkeypatch, reply=real_shaped_reply(usage=None))
    row = ask_and_get_row(client)
    assert row["status"] == db.STATUS_OK
    assert row["output_tokens"] is None


def test_not_completed_reply(monkeypatch, client):
    fake_gemini(monkeypatch, reply=real_shaped_reply(status="failed"))
    row = ask_and_get_row(client)
    assert row["status"] == db.STATUS_NOT_COMPLETED
    assert row["error_type"] == "failed"


def test_reply_with_errors_is_not_ok(monkeypatch, client):
    errors = [SimpleNamespace(code="oops", message="something broke")]
    fake_gemini(monkeypatch, reply=real_shaped_reply(errors=errors))
    row = ask_and_get_row(client)
    assert row["status"] == db.STATUS_NOT_COMPLETED
    assert row["error_message"] is None


class FakeHttpError(Exception):
    """Same attributes the SDK's GenAiError has."""

    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@pytest.mark.parametrize("code", [429, 503])
def test_http_error_saves_status_and_code(monkeypatch, client, code):
    fake_gemini(monkeypatch, error=FakeHttpError(code, "try again later"))
    row = ask_and_get_row(client)
    assert row["status"] == db.STATUS_UPSTREAM_ERROR
    assert row["http_status"] == code
    assert row["error_type"] == "FakeHttpError"
    assert row["latency_upstream_ms"] is not None


def test_timeout(monkeypatch, client):
    fake_gemini(monkeypatch, error=httpx.ReadTimeout("timed out"))
    assert ask_and_get_row(client)["status"] == db.STATUS_TIMEOUT


def test_cant_connect(monkeypatch, client):
    fake_gemini(monkeypatch, error=httpx.ConnectError("no route"))
    assert ask_and_get_row(client)["status"] == db.STATUS_CONNECTION_ERROR


def test_anything_else_is_internal_error(monkeypatch, client):
    fake_gemini(monkeypatch, error=RuntimeError("bug"))
    assert ask_and_get_row(client)["status"] == db.STATUS_INTERNAL_ERROR


def test_db_failure_does_not_break_the_answer(monkeypatch, client):
    fake_gemini(monkeypatch, reply=real_shaped_reply())

    def broken_insert(record):
        raise RuntimeError("disk full")

    monkeypatch.setattr(main.db, "insert_request", broken_insert)

    response = client.get("/ask", params={"prompt": "hello"})
    assert response.status_code == 200
    assert response.json() == {"text": "Hi, nice to meet you."}


# The tests below go through the real SDK, with only Gemini's HTTP API faked, so
# they get the exact objects and errors the SDK hands main.py (it never lets
# httpx's own errors out, and it returns a plain dict for a reply that doesn't
# match its schema).


def real_body(**overrides):
    """A gemini-3.5-flash reply as it comes over the wire."""
    body = {
        "id": "v1_abc",
        "model": "gemini-3.5-flash",
        "status": "completed",
        "steps": [
            {"type": "user_input", "content": [{"type": "text", "text": "hello"}]},
            {"type": "model_output", "content": [{"type": "text", "text": "Hi, nice to meet you."}]},
        ],
        "usage": {"total_input_tokens": 7, "total_output_tokens": 7, "total_tokens": 401},
    }
    body.update(overrides)
    return body


def fake_gemini_http(monkeypatch, handler, **http_options):
    http = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)  # like the SDK's own client
    sdk = genai.Client(api_key="fake", http_options=types.HttpOptions(httpx_client=http, **http_options))
    monkeypatch.setattr(main, "client", sdk)


def test_real_sdk_good_reply(monkeypatch, client):
    fake_gemini_http(monkeypatch, lambda request: httpx.Response(200, json=real_body()))

    response = client.get("/ask", params={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.json() == {"text": "Hi, nice to meet you."}
    assert row["status"] == db.STATUS_OK
    assert row["interaction_id"] == "v1_abc"
    assert row["total_tokens"] == 401


def test_real_sdk_rows_keep_the_model_the_request_was_sent_to(monkeypatch, client):
    # A reply can name another model than the one asked for, e.g. the version
    # behind it. Rows for cache hits and failures only have the one asked for,
    # so the same requests were split under two names, and filtering by
    # GEMINI_MODEL left out every answer Gemini wrote.
    monkeypatch.setattr(main, "response_cache", ResponseCache())
    error = {"error": {"code": 503, "message": "Try again later.", "status": "UNAVAILABLE"}}
    replies = [httpx.Response(200, json=real_body(model=f"{main.MODEL}-001")), httpx.Response(503, json=error)]

    def handler(request):
        if request.url.path.endswith(":countTokens"):
            return httpx.Response(200, json={"totalTokens": 3})
        return replies.pop(0)

    fake_gemini_http_like_main(monkeypatch, handler)
    for prompt in ["hello", "hello", "hello again"]:  # answered, from the cache, failed
        client.post("/ask", json={"prompt": prompt, "cache": "use"})
    rows = db.fetch_requests()

    assert sorted((row["status"], row["cache_status"]) for row in rows) == [
        (db.STATUS_OK, "hit"), (db.STATUS_OK, "miss"), (db.STATUS_UPSTREAM_ERROR, "miss"),
    ]
    assert [row["model"] for row in rows] == [main.MODEL] * 3
    assert [group["model"] for group in db.summarize_requests()["by_model"]] == [main.MODEL]
    assert db.summarize_requests(model=main.MODEL)["requests"] == 3


def test_real_sdk_timeout(monkeypatch, client):
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    fake_gemini_http(monkeypatch, handler)
    row = ask_and_get_row(client)
    assert row["status"] == db.STATUS_TIMEOUT
    assert row["error_type"] == "APITimeoutError"


def test_gemini_client_has_a_timeout():
    # without one, a call on a dead connection (e.g. after the computer slept) waits forever
    assert main.client._api_client._http_options.timeout == int(main.GEMINI_TIMEOUT_SECONDS * 1000)


def test_timeout_comes_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "30")
    assert main._timeout_seconds() == 30


def test_timeout_defaults_to_2_minutes(monkeypatch):
    monkeypatch.delenv("GEMINI_TIMEOUT_SECONDS", raising=False)
    assert main._timeout_seconds() == 120


@pytest.mark.parametrize("value", ["0", "-5", "9", "nan", "86400.5", "86401", "1e10", "inf"])
def test_timeout_must_be_from_10_seconds_to_a_day(monkeypatch, value):
    # Gemini answers a shorter deadline with 400 "Minimum allowed deadline is 10s",
    # and NaN or infinity can't be turned into the SDK's milliseconds. A socket
    # can't wait as long as 1e10 seconds, so every call failed with a 500
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", value)
    with pytest.raises(ValueError, match="must be from 10 to 86400 seconds"):
        main._timeout_seconds()


@pytest.mark.parametrize("value", ["10", "86400"])
def test_timeout_of_10_seconds_or_a_day_is_allowed(monkeypatch, value):
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", value)
    assert main._timeout_seconds() == float(value)


def test_ask_py_checks_the_timeout_as_the_server_does():
    # ask.py has its own copy of the bounds, as it doesn't import main
    assert (ask.MIN_TIMEOUT_SECONDS, ask.MAX_TIMEOUT_SECONDS) == (main.MIN_TIMEOUT_SECONDS, main.MAX_TIMEOUT_SECONDS)


def _start_main_again(monkeypatch, in_a_worker=False, **env):
    """Run main.py's startup again, as a module of its own, with these env vars
    (None leaves one out). in_a_worker runs it as in a process multiprocessing
    started, as uvicorn --workers starts each worker; otherwise it runs as in a
    process started on its own, also when pytest itself runs in such a process."""
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)  # not the developer's .env
    monkeypatch.setattr(multiprocessing, "parent_process", (lambda: object()) if in_a_worker else (lambda: None))
    for name, value in env.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    spec = importlib.util.spec_from_file_location("main_started_again", main.__file__)
    started = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, started)
    spec.loader.exec_module(started)
    return started


@pytest.mark.parametrize("value", ["", "  "])
def test_empty_model_stops_startup(monkeypatch, value):
    # The server used to start, and then every request failed: the SDK refuses
    # an empty model ("model is required.") before sending anything, so each
    # one was a 500. A name of only spaces can't be a model either.
    with pytest.raises(ValueError, match="GEMINI_MODEL is empty"):
        _start_main_again(monkeypatch, GEMINI_MODEL=value)


def test_model_that_isnt_utf_8_stops_startup(monkeypatch):
    # The environment gets the byte \xe9, which Python reads as "\udce9". The
    # server used to start, and then every request was a 500 whose row couldn't
    # be saved: the SDK can't count tokens for that name, nor sqlite3 store it
    with pytest.raises(ValueError, match="GEMINI_MODEL isn't valid UTF-8"):
        _start_main_again(monkeypatch, GEMINI_MODEL="gemini-3.5-flash\udce9")


@pytest.mark.parametrize("value", ["86401", "1e10", "inf"])
def test_timeout_over_a_day_stops_startup(monkeypatch, value):
    # The server used to start with 1e10, and then every request failed with a
    # 500 before anything was sent: the socket can't take a timeout that long
    with pytest.raises(ValueError) as raised:
        _start_main_again(monkeypatch, GEMINI_TIMEOUT_SECONDS=value)
    assert str(raised.value) == (
        "GEMINI_TIMEOUT_SECONDS must be from 10 to 86400 seconds (Gemini refuses a shorter deadline)"
    )


def test_timeout_of_a_day_starts(monkeypatch):
    started = _start_main_again(monkeypatch, GEMINI_TIMEOUT_SECONDS="86400")
    assert started.GEMINI_TIMEOUT_SECONDS == 86400
    assert started.client._api_client._http_options.timeout == 86400 * 1000


def test_model_comes_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    assert main._model() == "gemini-3.5-flash-lite"


def test_model_defaults_to_gemini_3_5_flash(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert main._model() == "gemini-3.5-flash"


# Every setting main.py refuses when it's imported, and the error it refuses it with
BAD_SETTINGS = [
    pytest.param({"GEMINI_API_KEY": None}, RuntimeError, "GEMINI_API_KEY not set", id="no-api-key"),
    pytest.param({"GEMINI_TIMEOUT_SECONDS": "soon"}, ValueError, "could not convert", id="timeout-not-a-number"),
    pytest.param({"GEMINI_TIMEOUT_SECONDS": "5"}, ValueError, "GEMINI_TIMEOUT_SECONDS must be", id="short-timeout"),
    pytest.param({"GEMINI_MODEL": " "}, ValueError, "GEMINI_MODEL is empty", id="blank-model"),
    pytest.param({"GEMINI_MODEL": "gemini-3.5-flash\udce9"}, ValueError, "GEMINI_MODEL isn't valid UTF-8",
                 id="model-not-utf-8"),
    pytest.param({"COMPRESSION_LEVEL": "most"}, ValueError, "unknown compression pipeline", id="unknown-compression"),
    pytest.param({"CACHE_ENABLED": "yes"}, ValueError, "CACHE_ENABLED must be", id="cache-enabled-yes"),
    # these two are only read when CACHE_ENABLED isn't false, as it may be in the developer's env
    pytest.param({"CACHE_ENABLED": "true", "SEMANTIC_CACHE_ENABLED": "yes"}, ValueError,
                 "SEMANTIC_CACHE_ENABLED must be", id="semantic-yes"),
    pytest.param({"CACHE_ENABLED": "true", "EXACT_CACHE_ENABLED": "yes"}, ValueError, "EXACT_CACHE_ENABLED must be",
                 id="exact-yes"),
    pytest.param({"CACHE_MAX_ENTRIES": "lots"}, ValueError, "invalid literal for int", id="entries-not-a-number"),
    pytest.param({"CACHE_MAX_ENTRIES": "0"}, ValueError, "cache max_entries must be", id="no-entries"),
    pytest.param({"CACHE_TTL_SECONDS": "soon"}, ValueError, "could not convert", id="cache-ttl-not-a-number"),
    pytest.param({"CACHE_TTL_SECONDS": "0"}, ValueError, "cache ttl_seconds must be", id="no-cache-ttl"),
    # the db's folder can't be made where there's a file, main.py (POSIX and
    # Windows word the error differently, but both name the path)
    pytest.param({"TELEMETRY_DB_PATH": os.path.join(main.__file__, "telemetry.db")}, FileExistsError, "main.py",
                 id="db-path-in-a-file"),
]


@pytest.mark.parametrize("env, error, message", BAD_SETTINGS)
def test_bad_setting_stops_startup_with_its_error(monkeypatch, env, error, message):
    # as for the tests, the benchmarks, fastapi run and dev, and uvicorn without --workers
    with pytest.raises(error, match=message):
        _start_main_again(monkeypatch, **env)


@pytest.mark.parametrize("env, error, message", BAD_SETTINGS)
def test_bad_setting_stops_uvicorn_workers(monkeypatch, capsys, env, error, message):
    # uvicorn --workers started a worker that failed with the error again, and
    # again, forever: only a worker that exits with its STARTUP_FAILURE stops it
    with pytest.raises(SystemExit) as raised:
        _start_main_again(monkeypatch, in_a_worker=True, **env)

    assert raised.value.code == main.STARTUP_FAILURE == UVICORN_STARTUP_FAILURE
    last_line = capsys.readouterr().err.splitlines()[-1]  # of the traceback
    assert last_line.startswith(f"{error.__name__}: ") and message in last_line


def test_good_settings_start_in_a_worker(monkeypatch):
    started = _start_main_again(monkeypatch, in_a_worker=True)
    assert (started.MODEL, started.GEMINI_TIMEOUT_SECONDS) == (main.MODEL, main.GEMINI_TIMEOUT_SECONDS)


# setup_logging runs in the guard too, as load_dotenv does. Here logs/ would be
# made inside main.py, a file (POSIX and Windows raise different OSErrors)
def test_a_logs_folder_that_cant_be_made_stops_startup_with_its_error(monkeypatch):
    monkeypatch.setattr(log_setup, "LOG_DIR", log_setup.Path(main.__file__) / "logs")
    with pytest.raises(OSError, match="main.py"):
        _start_main_again(monkeypatch)


def test_a_logs_folder_that_cant_be_made_stops_uvicorn_workers(monkeypatch, capsys):
    monkeypatch.setattr(log_setup, "LOG_DIR", log_setup.Path(main.__file__) / "logs")
    with pytest.raises(SystemExit) as raised:
        _start_main_again(monkeypatch, in_a_worker=True)

    assert raised.value.code == main.STARTUP_FAILURE
    assert "main.py" in capsys.readouterr().err.splitlines()[-1]  # the OSError, at the end of the traceback


def test_bad_setting_stops_a_process_started_as_uvicorn_starts_workers(monkeypatch, tmp_path, capfd):
    # The process runs this code with exec, so it imports main once it's running,
    # as a worker does. Unpickling a function from this file would import main
    # while the process is still being set up, before it has a parent_process
    monkeypatch.setenv("GEMINI_MODEL", " ")
    code = f"import pathlib, log_setup; log_setup.LOG_DIR = pathlib.Path({str(tmp_path)!r}); import main"
    process = multiprocessing.get_context("spawn").Process(target=exec, args=(code, {}))
    process.start()
    try:
        process.join(timeout=120)
    finally:
        process.kill()

    assert process.exitcode == UVICORN_STARTUP_FAILURE
    assert capfd.readouterr().err.splitlines()[-1].startswith("ValueError: GEMINI_MODEL is empty")


def test_real_sdk_sends_the_timeout_to_gemini_once_tokens_are_counted(monkeypatch, client):
    # Why the timeout has a minimum: after the SDK's first count_tokens call the
    # reply request carries the deadline too, and Gemini refuses one under 10s.
    seen = {}

    def handler(request):
        if request.url.path.endswith(":countTokens"):
            return httpx.Response(200, json={"totalTokens": 3})
        seen["deadline"] = request.headers.get("x-server-timeout")
        return httpx.Response(200, json=real_body())

    fake_gemini_http_like_main(monkeypatch, handler)
    assert client.post("/ask", json={"prompt": "hello"}).status_code == 200
    assert seen["deadline"] == str(math.ceil(main.GEMINI_TIMEOUT_SECONDS))


def fake_gemini_http_like_main(monkeypatch, handler):
    """fake_gemini_http with the timeout and retry settings main.client has, and
    tokens counted through it too."""
    options = main.client._api_client._http_options
    fake_gemini_http(monkeypatch, handler, timeout=options.timeout, retry_options=options.retry_options)
    monkeypatch.setattr(main.model_package.tokenizer, "client", main.client)
    monkeypatch.delattr(main.model_package.tokenizer, "count")


@pytest.mark.parametrize("call", [":countTokens", "/interactions"])
@pytest.mark.parametrize("answer, http_code", [(503, 502), (504, 502), (429, 429), ("timeout", 504)])
def test_real_sdk_sends_a_call_that_failed_only_once(monkeypatch, client, call, answer, http_code):
    # The client gets the error and decides whether to try again. The SDK would
    # send it up to 4 times, each one waiting up to GEMINI_TIMEOUT_SECONDS.
    sent = []

    def handler(request):
        sent.append(request.url.path)
        if not request.url.path.endswith(call):
            return httpx.Response(200, json={"totalTokens": 3})
        if answer == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        error = {"error": {"code": answer, "message": "Try again later.", "status": "UNAVAILABLE"}}
        return httpx.Response(answer, json=error)

    fake_gemini_http_like_main(monkeypatch, handler)
    response = client.post("/ask", json={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert len([path for path in sent if path.endswith(call)]) == 1
    assert response.status_code == http_code
    assert response.json()["detail"]["status"] == row["status"]
    if answer == "timeout":
        assert row["status"] == db.STATUS_TIMEOUT
    else:
        assert row["status"] == db.STATUS_UPSTREAM_ERROR
        assert row["http_status"] == answer


def test_real_sdk_cant_connect(monkeypatch, client):
    def handler(request):
        raise httpx.ConnectError("no route", request=request)

    fake_gemini_http(monkeypatch, handler)
    row = ask_and_get_row(client)
    assert row["status"] == db.STATUS_CONNECTION_ERROR
    assert row["error_type"] == "APIConnectionError"
    assert row["error_message"] is None


def test_real_sdk_http_error_keeps_metadata_only(monkeypatch, client):
    error = {"error": {"code": 400, "message": "Request contains an invalid argument.", "status": "INVALID_ARGUMENT"}}
    fake_gemini_http(monkeypatch, lambda request: httpx.Response(400, json=error))
    row = ask_and_get_row(client)
    assert row["status"] == db.STATUS_UPSTREAM_ERROR
    assert row["http_status"] == 400
    assert row["error_type"] == "BadRequestError"
    assert row["error_message"] is None


@pytest.mark.parametrize("code, http_code", [(429, 429), (503, 502)])
def test_real_sdk_token_count_http_error(monkeypatch, client, code, http_code):
    # models.count_tokens raises the SDK's other error class, which has .code, not .status_code
    error = {"error": {"code": code, "message": "Try again later.", "status": "UNAVAILABLE"}}

    def handler(request):
        if request.url.path.endswith(":countTokens"):
            return httpx.Response(code, json=error)
        return httpx.Response(200, json=real_body())

    fake_gemini_http(monkeypatch, handler)
    monkeypatch.setattr(main.model_package.tokenizer, "client", main.client)
    monkeypatch.delattr(main.model_package.tokenizer, "count")  # count through the SDK again

    response = client.post("/ask", json={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.status_code == http_code
    assert row["status"] == db.STATUS_UPSTREAM_ERROR
    assert row["http_status"] == code
    assert row["error_type"] == ("ClientError" if code < 500 else "ServerError")
    assert row["error_message"] is None


def test_real_sdk_token_count_timeout(monkeypatch, client):
    def handler(request):
        if request.url.path.endswith(":countTokens"):
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json=real_body())

    fake_gemini_http(monkeypatch, handler)
    monkeypatch.setattr(main.model_package.tokenizer, "client", main.client)
    monkeypatch.delattr(main.model_package.tokenizer, "count")

    response = client.post("/ask", json={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.status_code == 504
    assert row["status"] == db.STATUS_TIMEOUT


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(200, text="<html>Sign in to continue</html>", headers={"content-type": "text/html"}),
        httpx.Response(200, text='{"totalTokens": 3', headers={"content-type": "application/json"}),
        httpx.Response(200, text=""),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"totalTokens": "lots"}),
        httpx.Response(200, json=5),
        httpx.Response(200, json=True),
        httpx.Response(200, json={"totalTokens": {"value": 3}}),
        httpx.Response(200, json={"totalTokens": [{"value": 3}]}),
    ],
    ids=[
        "html", "cut-off-json", "empty", "no-count", "count-not-a-number",
        "bare-number", "bare-true", "count-in-an-object", "count-in-a-list",
    ],
)
def test_real_sdk_token_count_reply_it_cant_read(monkeypatch, client, reply):
    # e.g. a proxy in between that answers with its own page: an upstream error,
    # as the same reply to interactions.create is, not a failure of ours
    sent = []

    def handler(request):
        if request.url.path.endswith(":countTokens"):
            return reply
        sent.append(request)
        return httpx.Response(200, json=real_body())

    fake_gemini_http_like_main(monkeypatch, handler)
    response = client.post("/ask", json={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.status_code == 502
    assert response.json()["detail"]["status"] == db.STATUS_UPSTREAM_ERROR
    assert row["status"] == db.STATUS_UPSTREAM_ERROR
    assert row["http_status"] == 200
    assert row["error_message"] is None
    assert sent == []


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(200, text='{"totalTokens": ' + "1" * 5000 + "}", headers={"content-type": "application/json"}),
        httpx.Response(503, text='{"error": {"code": ' + "5" * 5000 + "}}", headers={"content-type": "application/json"}),
        httpx.Response(
            503, content="<html>Servicio no disponible, caf\xe9</html>".encode("latin-1"),
            headers={"content-type": "text/html; charset=iso-8859-1"},
        ),
    ],
    ids=["count-too-long", "error-code-too-long", "error-page-not-utf-8"],
)
def test_real_sdk_token_count_reply_it_cant_read_or_tell_the_code_of(monkeypatch, client, reply):
    # json.loads refuses a number of over 4300 digits, and an error reply that isn't
    # UTF-8, with plain ValueErrors that don't say what the HTTP code was. The same
    # replies to interactions.create are upstream errors too
    sent = []

    def handler(request):
        if request.url.path.endswith(":countTokens"):
            return reply
        sent.append(request)
        return httpx.Response(200, json=real_body())

    fake_gemini_http_like_main(monkeypatch, handler)
    response = client.post("/ask", json={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.status_code == 502
    assert response.json()["detail"]["status"] == db.STATUS_UPSTREAM_ERROR
    assert row["status"] == db.STATUS_UPSTREAM_ERROR
    assert row["http_status"] is None
    assert row["error_message"] is None
    assert sent == []


def count_tokens_by_text(counts, sent):
    """A handler whose countTokens answers counts[text] for each text it's asked to count."""
    def handler(request):
        if request.url.path.endswith(":countTokens"):
            [content] = json.loads(request.content)["contents"]
            return httpx.Response(200, json={"totalTokens": counts[content["parts"][0]["text"]]})
        sent.append(request)
        return httpx.Response(200, json=real_body())

    return handler


SPACED_CODE = "```python\nx    =    1\n```"
SPACED_CODE_COMPRESSED = main.pipeline.compress(main.pipeline.Prompt(SPACED_CODE), ["code"]).text


@pytest.mark.parametrize(
    "body, counts",
    [
        ({"prompt": "hello"}, {"hello": 2**63}),
        ({"prompt": "hello"}, {"hello": 10**30}),
        ({"prompt": "hello"}, {"hello": -1}),
        ({"prompt": "hello", "system": "Be brief."}, {"hello": 2**63 - 1, "Be brief.": 1}),
        # concise adds a system prompt, so only the counts after compression add up to 2**63
        ({"prompt": "hello", "stages": ["concise"]}, {"hello": 2**63 - 1, main.pipeline.CONCISE_INSTRUCTION: 1}),
        # code shortens the prompt, so only the counts before compression add up to 2**63
        (
            {"prompt": SPACED_CODE, "system": "Be brief.", "stages": ["code"]},
            {SPACED_CODE: 2**63 - 1, SPACED_CODE_COMPRESSED: 1, "Be brief.": 1},
        ),
    ],
    ids=[
        "2**63", "10**30", "negative", "two-that-add-up-to-2**63",
        "compressed-counts-add-up-to-2**63", "uncompressed-counts-add-up-to-2**63",
    ],
)
def test_real_sdk_token_count_reply_with_a_count_the_db_cant_hold(monkeypatch, client, body, counts):
    # The db's INTEGER columns hold up to 2**63 - 1. A bigger count, or two that add
    # up to more (the prompt's and the system prompt's), couldn't be saved, and the
    # request was answered 200 with the request_id of a row that wasn't there. A
    # negative count isn't one either
    sent = []
    fake_gemini_http_like_main(monkeypatch, count_tokens_by_text(counts, sent))
    response = client.post("/ask", json=body)
    [row] = db.fetch_requests()

    assert response.status_code == 502
    assert response.json()["detail"] == {"status": db.STATUS_UPSTREAM_ERROR, "request_id": row["request_id"]}
    assert row["status"] == db.STATUS_UPSTREAM_ERROR
    assert row["http_status"] == 200
    assert row["input_tokens_raw"] is None
    assert sent == []


@pytest.mark.parametrize(
    "body, counts",
    [
        ({"prompt": "hello"}, {"hello": 2**63 - 1}),
        ({"prompt": "hello", "system": "Be brief."}, {"hello": 2**63 - 2, "Be brief.": 1}),
    ],
    ids=["one-count", "two-that-add-up-to-it"],
)
def test_real_sdk_biggest_token_count_the_db_holds_is_saved(monkeypatch, client, body, counts):
    sent = []
    fake_gemini_http_like_main(monkeypatch, count_tokens_by_text(counts, sent))
    response = client.post("/ask", json=body)
    [row] = db.fetch_requests()

    assert response.status_code == 200
    assert response.json()["request_id"] == row["request_id"]
    assert row["status"] == db.STATUS_OK
    assert row["input_tokens_raw"] == row["input_tokens_compressed"] == 2**63 - 1
    assert len(sent) == 1


def test_real_sdk_token_count_that_fails_before_sending_is_ours(monkeypatch, client):
    # the SDK refuses some model names with a ValueError too, before anything is sent
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(200, json={"totalTokens": 3})

    fake_gemini_http_like_main(monkeypatch, handler)
    monkeypatch.setattr(main.model_package.tokenizer, "model", "gemini-3.5-flash?alt=sse")
    response = client.post("/ask", json={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.status_code == 500
    assert row["status"] == db.STATUS_INTERNAL_ERROR
    assert row["error_type"] == "ValueError"
    assert sent == []


@pytest.mark.parametrize("call", [":countTokens", "/interactions"])
@pytest.mark.parametrize("reply", ["corrupt-gzip", "redirect-loop"])
def test_real_sdk_reply_that_doesnt_get_through_is_a_connection_error(monkeypatch, client, call, reply):
    # httpx raises for a body its Content-Encoding says is gzip but isn't, and for
    # a proxy that keeps redirecting (e.g. to a sign-in page and back).
    # interactions.create turns that into its APIConnectionError, models.count_tokens
    # lets it out as it is, and both get the same status
    def handler(request):
        if request.url.path.endswith(call):
            if reply == "corrupt-gzip":
                return httpx.Response(200, headers={"content-encoding": "gzip"}, stream=httpx.ByteStream(b"not gzip"))
            return httpx.Response(302, headers={"location": str(request.url)})
        if request.url.path.endswith(":countTokens"):
            return httpx.Response(200, json={"totalTokens": 3})
        return httpx.Response(200, json=real_body())

    fake_gemini_http_like_main(monkeypatch, handler)
    response = client.post("/ask", json={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.status_code == 502
    assert response.json()["detail"]["status"] == db.STATUS_CONNECTION_ERROR
    assert row["status"] == db.STATUS_CONNECTION_ERROR
    assert row["http_status"] is None
    assert row["error_message"] is None


def test_real_sdk_http_error_in_a_list_keeps_metadata_only(monkeypatch, client):
    # the shape a project with no prepaid credits left gets back (message shortened)
    error = [{"error": {"code": 402, "message": "Your prepayment credits are depleted.", "status": "RESOURCE_EXHAUSTED"}}]
    fake_gemini_http(monkeypatch, lambda request: httpx.Response(402, json=error))
    row = ask_and_get_row(client)
    assert row["status"] == db.STATUS_UPSTREAM_ERROR
    assert row["http_status"] == 402
    assert row["error_message"] is None


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(200, text=json.dumps(real_body()), headers={"content-type": "text/plain"}),
        httpx.Response(200, text=json.dumps(real_body())[:-5], headers={"content-type": "application/json"}),
        httpx.Response(201, json=real_body()),
    ],
    ids=["not-json-content-type", "cut-off-json", "201"],
)
def test_real_sdk_reply_it_cant_read_isnt_stored(monkeypatch, client, reply):
    # the SDK's error message has the whole reply (prompt and answer) in it
    fake_gemini_http(monkeypatch, lambda request: reply)
    row = ask_and_get_row(client)
    assert row["status"] == db.STATUS_UPSTREAM_ERROR
    assert row["http_status"] == reply.status_code
    assert row["error_message"] is None
    stored = " ".join(str(v) for v in row.values())
    assert "hello" not in stored
    assert "nice to meet you" not in stored


def test_real_sdk_reply_without_status(monkeypatch, client):
    body = real_body()
    del body["status"]
    fake_gemini_http(monkeypatch, lambda request: httpx.Response(200, json=body))

    response = client.get("/ask", params={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.status_code == 200
    assert row["status"] == db.STATUS_NOT_COMPLETED
    assert row["error_type"] is None
    assert row["interaction_id"] == "v1_abc"
    assert row["total_tokens"] == 401  # still read from the dict


def test_real_sdk_reply_without_status_or_text(monkeypatch, client):
    body = real_body(steps=real_body()["steps"][:1])  # only the user's input, no answer
    del body["status"]
    fake_gemini_http(monkeypatch, lambda request: httpx.Response(200, json=body))

    response = client.get("/ask", params={"prompt": "hello"})

    assert response.json() == {"text": ""}  # same as for a typed reply with no text


TOKEN_FIELDS = {  # Gemini's usage field -> column
    "total_input_tokens": "input_tokens_reported",
    "total_output_tokens": "output_tokens",
    "total_thought_tokens": "thought_tokens",
    "total_cached_tokens": "cached_tokens",
    "total_tokens": "total_tokens",
}


@pytest.mark.parametrize("field, column", list(TOKEN_FIELDS.items()))
def test_real_sdk_token_count_that_isnt_a_number(monkeypatch, client, field, column):
    usage = {**dict.fromkeys(TOKEN_FIELDS, 7), field: "lots"}
    fake_gemini_http(monkeypatch, lambda request: httpx.Response(200, json=real_body(usage=usage)))

    response = client.get("/ask", params={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.json() == {"text": "Hi, nice to meet you."}
    assert row["status"] == db.STATUS_OK
    assert row[column] is None  # not stored, the summary adds these up
    assert all(row[other] == 7 for other in TOKEN_FIELDS.values() if other != column)
    assert db.summarize_requests()["tokens"][column] is None


@pytest.mark.parametrize(
    "value, saved", [(2**63, None), (10**30, None), (-1, None), (2**63 - 1, 2**63 - 1)],
    ids=["2**63", "10**30", "negative", "2**63-1"],
)
@pytest.mark.parametrize("field, column", list(TOKEN_FIELDS.items()))
def test_real_sdk_token_count_the_db_cant_hold_is_saved_as_null(monkeypatch, client, field, column, value, saved):
    # The db's INTEGER columns hold up to 2**63 - 1. A bigger number couldn't be
    # saved, and the request was answered with the request_id of a row that wasn't
    # there. It's left out like a count that isn't a number, and so is a negative
    # one. over_limit_by, worked out from output_tokens, fits too
    usage = {**dict.fromkeys(TOKEN_FIELDS, 7), field: value}
    fake_gemini_http(monkeypatch, lambda request: httpx.Response(200, json=real_body(usage=usage)))

    response = client.post("/ask", json={"prompt": "hello", "soft_output_limit": 5})
    [row] = db.fetch_requests()

    assert response.status_code == 200
    assert response.json()["request_id"] == row["request_id"]
    assert row["status"] == db.STATUS_OK
    assert row[column] == saved
    assert all(row[other] == 7 for other in TOKEN_FIELDS.values() if other != column)
    assert row["over_limit_by"] == (None if row["output_tokens"] is None else row["output_tokens"] - 5)
    assert db.summarize_requests()["tokens"][column] == saved


@pytest.mark.parametrize("bad_id", [["v1_abc"], {"id": "v1_abc"}, 5])
def test_real_sdk_id_that_isnt_a_string(monkeypatch, client, bad_id):
    # sqlite can't store a list or dict, which would lose the whole row
    fake_gemini_http(monkeypatch, lambda request: httpx.Response(200, json=real_body(id=bad_id)))

    response = client.get("/ask", params={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.status_code == 200
    assert row["status"] == db.STATUS_OK
    assert row["interaction_id"] is None
    assert row["total_tokens"] == 401


@pytest.mark.parametrize(
    "errors, message",
    [(5, "5"), ({"code": "RESOURCE_EXHAUSTED", "message": "quota"}, "RESOURCE_EXHAUSTED: quota")],
    ids=["number", "one-error-not-in-a-list"],
)
def test_real_sdk_errors_that_arent_a_list(monkeypatch, client, errors, message):
    # not a list, so the SDK hands back a dict
    fake_gemini_http(monkeypatch, lambda request: httpx.Response(200, json=real_body(errors=errors)))

    response = client.get("/ask", params={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.status_code == 200
    assert row["status"] == db.STATUS_NOT_COMPLETED
    assert row["error_message"] is None


# JSON can escape half of a surrogate pair on its own: the second half ("\udce9"),
# or the first ("\ud83d"), as an emoji cut in two leaves. The SDK's schema check
# refuses that, so it reads such a reply with json.loads, which keeps it, and then
# neither sqlite3 nor a UTF-8 JSON reply can take it. A whole pair ("\ud83d\ude00",
# how json.dumps writes the emoji) is read as one character, and is fine.
HALF_PAIR_TEXT = "Hi \U0001F600 \udce9 \ud83d"  # apart, so the halves don't make a pair
HALF_PAIR_TEXT_SENT = "Hi \U0001F600 \ufffd \ufffd"  # U+FFFD, the replacement character


def json_reply(body, status_code=200):
    """The body as json.dumps writes it. httpx's json= can't send half a pair."""
    return httpx.Response(status_code, content=json.dumps(body), headers={"content-type": "application/json"})


def reply_with_text(text):
    return json_reply(real_body(steps=[{"type": "model_output", "content": [{"type": "text", "text": text}]}]))


@pytest.mark.parametrize("half", ["\udce9", "\ud83d"], ids=["second-half", "first-half"])
def test_real_sdk_id_with_half_a_surrogate_pair(monkeypatch, client, half):
    # sqlite3 couldn't save it, so the row was lost and the 200 had the request_id of no row
    fake_gemini_http(monkeypatch, lambda request: json_reply(real_body(id="v1_" + half)))

    response = client.post("/ask", json={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.status_code == 200
    assert response.json()["request_id"] == row["request_id"]
    assert row["status"] == db.STATUS_OK
    assert row["interaction_id"] == "v1_\ufffd"
    assert row["total_tokens"] == 401


def test_real_sdk_status_with_half_a_surrogate_pair(monkeypatch, client):
    # copied into error_type, so the row was lost the same way, and the 502 had its request_id
    fake_gemini_http(monkeypatch, lambda request: json_reply(real_body(status="fail\udce9ed")))

    response = client.post("/ask", json={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.status_code == 502
    assert response.json()["detail"] == {"status": db.STATUS_NOT_COMPLETED, "request_id": row["request_id"]}
    assert row["status"] == db.STATUS_NOT_COMPLETED
    assert row["error_type"] == "fail\ufffded"


@pytest.mark.parametrize("method", ["POST", "GET"])
def test_real_sdk_text_with_half_a_surrogate_pair(monkeypatch, client, method):
    # The answer couldn't be sent as UTF-8 JSON, so the request failed with a 500
    # after its row was saved as ok
    fake_gemini_http(monkeypatch, lambda request: reply_with_text(HALF_PAIR_TEXT))

    if method == "POST":
        response = client.post("/ask", json={"prompt": "hello"})
    else:
        response = client.get("/ask", params={"prompt": "hello"})
    [row] = db.fetch_requests()

    assert response.status_code == 200
    assert response.json()["text"] == HALF_PAIR_TEXT_SENT
    assert row["status"] == db.STATUS_OK


def test_real_sdk_text_with_half_a_surrogate_pair_is_cached_as_it_was_sent(monkeypatch, client):
    # It was cached as it came, so every hit failed with a 500 too, and so did GET /cache
    monkeypatch.setattr(main, "response_cache", ResponseCache())
    monkeypatch.setattr(main, "SEMANTIC_CACHE_ENABLED", True)
    stored = []
    monkeypatch.setattr(main.semantic, "store", lambda prompt, model, settings, answer: stored.append(answer))
    fake_gemini_http(monkeypatch, lambda request: reply_with_text(HALF_PAIR_TEXT))

    responses = [client.post("/ask", json={"prompt": "hello", "cache": "use"}) for _ in range(2)]
    listed = client.get("/cache")

    assert [response.status_code for response in responses] == [200, 200]
    assert [response.json()["text"] for response in responses] == [HALF_PAIR_TEXT_SENT] * 2
    assert [response.json()["cache_hit"] for response in responses] == [None, "exact"]
    assert sorted(row["cache_status"] for row in db.fetch_requests()) == ["hit", "miss"]
    assert listed.status_code == 200
    assert [entry["text"] for entry in listed.json()["entries"]] == [HALF_PAIR_TEXT_SENT]
    assert stored == [HALF_PAIR_TEXT_SENT]


@pytest.mark.parametrize(
    "reply",
    [
        json_reply(real_body(status="failed", errors=[{"code": "x\udce9", "message": "y\udce9"}])),
        json_reply({"error": {"code": 400, "message": "y\udce9", "status": "x\udce9"}}, status_code=400),
    ],
    ids=["listed-error", "http-error"],
)
def test_real_sdk_error_message_with_half_a_surrogate_pair(monkeypatch, reply):
    # /ask leaves messages out of its rows, but a record filled from Gemini can
    # always be saved, whatever it keeps
    fake_gemini_http(monkeypatch, lambda request: reply)
    record = db.RequestRecord(endpoint="/ask", model=main.MODEL)
    try:
        gemini_parse.fill_from_interaction(record, main.client.interactions.create(model=main.MODEL, input="hello"))
    except Exception as exc:
        gemini_parse.fill_from_error(record, exc)

    assert record.error_message == "x\ufffd: y\ufffd"
    [row] = db.fetch_requests(request_id=db.insert_request(record))
    assert row["error_message"] == "x\ufffd: y\ufffd"

"""Check POST /ask, the compression pipeline hook and the db migration for its columns.

Gemini is faked, so no real API calls are made. Uses a temp db.

Run from the project folder:
    uv run --with pytest pytest tests/test_post_ask.py -v
"""

import json
import os
import sqlite3
from types import SimpleNamespace

import pytest

os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")  # main.py needs one at import

from fastapi.testclient import TestClient  # noqa: E402

import db  # noqa: E402
import main  # noqa: E402
from compressor import pipeline  # noqa: E402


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


def ok_reply(text="hi"):
    return SimpleNamespace(
        id="v1_abc",
        status="completed",
        model="gemini-3.5-flash",
        output_text=text,
        errors=None,
        usage=SimpleNamespace(
            total_input_tokens=12,
            total_output_tokens=3,
            total_thought_tokens=20,
            total_cached_tokens=None,
            total_tokens=35,
        ),
    )


class RateLimited(Exception):
    status_code = 429


# ---------------------------------------------------------------- POST /ask


def test_post_ask_returns_text_and_saves_row(monkeypatch, client):
    sent = {}

    def fake_create(**kwargs):
        sent.update(kwargs)
        return ok_reply("Canberra")

    monkeypatch.setattr(main.client.interactions, "create", fake_create)

    response = client.post("/ask", json={"prompt": "capital?", "system": "be brief"})

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "Canberra"
    assert sent == {
        "model": "gemini-3.5-flash",
        "input": "capital?",
        "system_instruction": "be brief",
    }
    [row] = db.fetch_requests(request_id=body["request_id"])
    assert row["status"] == db.STATUS_OK
    assert row["compression"] == "none"
    assert row["latency_compress_ms"] >= 0
    assert row["latency_count_ms"] >= 0
    assert row["input_tokens_raw"] == 3  # user text plus system instruction
    assert row["input_tokens_compressed"] == 3
    assert row["input_tokens_reported"] == 12


def test_post_ask_without_system_doesnt_send_one(monkeypatch, client):
    sent = {}
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.update(kw) or ok_reply())

    client.post("/ask", json={"prompt": "hello"})

    assert "system_instruction" not in sent


def test_post_ask_rejects_unknown_stages(client):
    response = client.post("/ask", json={"prompt": "hello", "stages": ["zip"]})

    assert response.status_code == 422
    assert db.fetch_requests() == []


@pytest.mark.parametrize(("body", "error"), [
    ({"stages": ["code", "code"]}, "named more than once"),
    ({"stages": ["code", "concise", "code"]}, "named more than once"),
    ({"compression": "code+code"}, "unknown compression pipeline"),  # only presets are accepted here
])
def test_post_ask_rejects_a_stage_named_twice(monkeypatch, client, body, error):
    sent = []
    monkeypatch.setattr(main.client.interactions, "create", lambda **kwargs: sent.append(kwargs) or ok_reply())

    response = client.post("/ask", json={"prompt": "```python\nx  =  1\n```", **body})

    assert response.status_code == 422
    assert error in response.text
    assert sent == []
    assert db.fetch_requests() == []


def test_post_ask_failure_still_gives_request_id(monkeypatch, client):
    def fake_create(**kwargs):
        raise RateLimited("slow down")

    monkeypatch.setattr(main.client.interactions, "create", fake_create)

    response = client.post("/ask", json={"prompt": "hello"})

    assert response.status_code == 429
    detail = response.json()["detail"]
    assert detail["status"] == db.STATUS_UPSTREAM_ERROR
    [row] = db.fetch_requests(request_id=detail["request_id"])
    assert row["http_status"] == 429


@pytest.mark.parametrize("unfinished", [
    {"status": "failed"},
    {"status": "incomplete"},
    {"errors": [SimpleNamespace(code="oops", message="something broke")]},
])
def test_post_ask_reply_gemini_didnt_finish_is_a_502(monkeypatch, client, unfinished):
    reply = ok_reply("half an answ")
    for key, value in unfinished.items():
        setattr(reply, key, value)
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: reply)

    response = client.post("/ask", json={"prompt": "hello"})

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail["status"] == db.STATUS_NOT_COMPLETED
    assert "half an answ" not in response.text
    [row] = db.fetch_requests(request_id=detail["request_id"])
    assert row["status"] == db.STATUS_NOT_COMPLETED
    assert row["total_tokens"] == 35  # the tokens it used are still counted


def test_post_ask_runs_the_stages(monkeypatch, client):
    sent = {}
    monkeypatch.setitem(pipeline.STAGES, "shout", lambda p: pipeline.Prompt(p.text.upper(), p.system))
    monkeypatch.setitem(pipeline.STAGES, "exclaim", lambda p: pipeline.Prompt(p.text + "!", p.system))
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.update(kw) or ok_reply())

    response = client.post("/ask", json={"prompt": "hello", "stages": ["shout", "exclaim"]})

    assert sent["input"] == "HELLO!"
    [row] = db.fetch_requests(request_id=response.json()["request_id"])
    assert row["compression"] == "shout+exclaim"


def long_reply(output_tokens):
    """A good reply that used `output_tokens` output tokens."""
    reply = ok_reply("a long answer")
    reply.usage.total_output_tokens = output_tokens
    return reply


@pytest.mark.parametrize("method", ["get", "post"])
def test_soft_limit_is_off_by_default(monkeypatch, client, method):
    sent = {}
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.update(kw) or ok_reply("x" * 99))

    if method == "get":
        client.get("/ask", params={"prompt": "hello"})
    else:
        assert client.post("/ask", json={"prompt": "hello"}).json()["over_limit"] is False

    assert "system_instruction" not in sent  # "none" compression sends the prompt untouched
    assert "generation_config" not in sent  # and there's never a hard cap
    [row] = db.fetch_requests()
    assert row["soft_output_limit"] is None and row["over_limit"] is None


def test_soft_limit_is_sent_when_the_client_asks(monkeypatch, client):
    sent = {}
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.update(kw) or ok_reply())

    response = client.post("/ask", json={"prompt": "hello", "soft_output_limit": 400})

    assert sent["system_instruction"] == main.length_hint(400)
    [row] = db.fetch_requests(request_id=response.json()["request_id"])
    assert row["soft_output_limit"] == 400


def test_soft_limit_goes_after_the_clients_system_prompt(monkeypatch, client):
    sent = {}
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.update(kw) or ok_reply())

    client.post("/ask", json={"prompt": "hello", "system": "be nice", "soft_output_limit": 300})

    assert sent["system_instruction"] == "be nice\n\n" + main.length_hint(300)
    assert "300 tokens" in main.length_hint(300) and "225 words" in main.length_hint(300)


def test_null_soft_limit_adds_nothing(monkeypatch, client):
    sent = {}
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.update(kw) or ok_reply())

    response = client.post("/ask", json={"prompt": "hello", "soft_output_limit": None})

    assert "system_instruction" not in sent
    [row] = db.fetch_requests(request_id=response.json()["request_id"])
    assert row["soft_output_limit"] is None
    assert row["over_limit"] is None and row["over_limit_by"] is None


@pytest.mark.parametrize("limit", [0, -5])
def test_post_ask_rejects_a_limit_below_one(client, limit):
    assert client.post("/ask", json={"prompt": "hello", "soft_output_limit": limit}).status_code == 422


@pytest.mark.parametrize("limit", [2**63, 10**20])
def test_ask_rejects_a_limit_too_big_to_save(monkeypatch, client, limit):
    # SQLite can't store it, so the reply would come back without a telemetry row
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())
    assert client.post("/ask", json={"prompt": "hello", "soft_output_limit": limit}).status_code == 422
    assert client.get("/ask", params={"prompt": "hello", "soft_output_limit": limit}).status_code == 422


@pytest.mark.parametrize("prompt", ["", " \n\t"])
def test_ask_rejects_an_empty_prompt(monkeypatch, client, prompt):
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())
    assert client.post("/ask", json={"prompt": prompt}).status_code == 422
    assert client.get("/ask", params={"prompt": prompt}).status_code == 422
    assert db.fetch_requests() == []


@pytest.mark.parametrize("body", [
    {"prompt": "caf\udce9"},  # a Latin-1 byte read in a C locale
    {"prompt": "x\ud83d"},  # the first half of an emoji
    {"prompt": "hello", "system": "caf\udce9"},
    {"prompt": "hello", "cache": "caf\udce9"},  # the 422 for any field sends the input back
])
def test_ask_rejects_text_that_isnt_unicode(monkeypatch, client, body):
    sent = []
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.append(kw) or ok_reply())

    # json.dumps sends the lone surrogate as a \u escape, which is valid JSON
    response = client.post("/ask", content=json.dumps(body), headers={"Content-Type": "application/json"})

    assert response.status_code == 422
    assert response.json()["detail"]
    assert sent == []
    assert db.fetch_requests() == []


@pytest.mark.parametrize("path, body, content_type", [
    ("/ask", b"\xff\xfe", "text/plain"),
    ("/ask", b"prompt=caf\xe9", "application/x-www-form-urlencoded"),
    ("/kb/pages", b"caf\xe9", "text/plain"),
    ("/kb/pages", b"\xff", None),
])
def test_a_body_that_isnt_json_or_utf8_gets_a_422(monkeypatch, client, path, body, content_type):
    # Unless it's sent as JSON the body is checked as bytes, which the 422 sends back
    sent = []
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.append(kw) or ok_reply())

    response = client.post(path, content=body, headers={"Content-Type": content_type} if content_type else {})

    assert response.status_code == 422
    assert response.json()["detail"]
    assert sent == []
    assert db.fetch_requests() == []


def strict_json(text):
    """json.loads, but without the NaN and Infinity that Python accepts and JSON doesn't have."""
    def refuse(constant):
        raise ValueError(f"{constant} isn't JSON")
    return json.loads(text, parse_constant=refuse)


@pytest.mark.parametrize("path, body", [
    ("/ask", '{"prompt": "hello", "soft_output_limit": NaN}'),
    ("/ask", '{"prompt": "hello", "soft_output_limit": Infinity}'),
    ("/ask", '{"prompt": "hello", "soft_output_limit": -1e400}'),  # too big for a float: -Infinity
    ("/ask", '{"prompt": NaN}'),
    ("/ask", '{"soft_output_limit": NaN}'),  # the missing prompt's error sends the whole body back
    ("/ask", '{"prompt": "caf\\udce9", "kb": Infinity}'),
    ("/kb/pages", '{"name": "notes", "text": NaN}'),
])
def test_a_number_that_json_cant_have_gets_a_422(monkeypatch, client, path, body):
    # Python reads NaN and Infinity in a request, but the 422 that sends them back
    # can't write them as JSON
    sent = []
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.append(kw) or ok_reply())

    response = client.post(path, content=body, headers={"Content-Type": "application/json"})

    assert response.status_code == 422
    assert strict_json(response.text)["detail"]
    assert sent == []
    assert db.fetch_requests() == []


def test_get_ask_takes_a_soft_limit(monkeypatch, client):
    sent = {}
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.update(kw) or ok_reply())

    client.get("/ask", params={"prompt": "hello", "soft_output_limit": 50})

    assert sent["system_instruction"] == main.length_hint(50)


def test_reply_under_the_limit_is_not_flagged(monkeypatch, client):
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: long_reply(100))

    response = client.post("/ask", json={"prompt": "essay", "soft_output_limit": 100})

    assert response.json()["over_limit"] is False
    [row] = db.fetch_requests(request_id=response.json()["request_id"])
    assert row["over_limit"] == 0 and row["over_limit_by"] == 0


def test_reply_over_the_limit_is_sent_back_whole_and_flagged(monkeypatch, client):
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: long_reply(250))

    response = client.post("/ask", json={"prompt": "essay", "soft_output_limit": 100})

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "a long answer" and body["over_limit"] is True
    [row] = db.fetch_requests(request_id=body["request_id"])
    assert row["status"] == db.STATUS_OK
    assert row["over_limit"] == 1 and row["over_limit_by"] == 150
    assert row["output_tokens"] == 250


def test_no_output_count_means_no_flag(monkeypatch, client):
    reply = ok_reply()
    reply.usage = None
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: reply)

    response = client.post("/ask", json={"prompt": "hello", "soft_output_limit": 100})

    [row] = db.fetch_requests(request_id=response.json()["request_id"])
    assert row["over_limit"] is None


def test_unknown_stage_raises():
    with pytest.raises(ValueError):
        pipeline.compress(pipeline.Prompt("hi"), ["nope"])


def test_unknown_preset_rejected(client):
    assert client.post("/ask", json={"prompt": "hi", "compression": "unknown"}).status_code == 422
    assert db.fetch_requests() == []


def test_preset_and_stage_list_are_mutually_exclusive(client):
    response = client.post("/ask", json={"prompt": "hi", "compression": "light", "stages": []})
    assert response.status_code == 422
    assert db.fetch_requests() == []


def test_explicit_empty_stages_override_configured_default(monkeypatch, client):
    sent = []
    monkeypatch.setattr(main, "DEFAULT_COMPRESSION", "light")
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.append(kw) or ok_reply())
    client.post("/ask", json={"prompt": "hi"})
    client.post("/ask", json={"prompt": "hi", "stages": []})
    assert sent[0]["system_instruction"] == pipeline.CONCISE_INSTRUCTION
    assert "system_instruction" not in sent[1]
    assert [row["compression"] for row in db.fetch_requests()] == ["concise", "none"]


def test_equivalent_preset_and_stage_list_share_cache(monkeypatch, client):
    from response_cache import ResponseCache

    monkeypatch.setattr(main, "response_cache", ResponseCache())
    calls = []
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: calls.append(kw) or ok_reply())
    original = client.post("/ask", json={"prompt": "hi", "compression": "full", "cache": "use"})
    repeated = client.post("/ask", json={"prompt": "hi", "stages": ["code", "concise"], "cache": "use"})
    assert original.json()["cache_status"] == "miss"
    assert repeated.json()["cache_status"] == "hit"
    assert len(calls) == 1
    assert all(row["compression"] == "code+concise" for row in db.fetch_requests())


def test_soft_limit_is_part_of_cache_identity(monkeypatch, client):
    from response_cache import ResponseCache

    monkeypatch.setattr(main, "response_cache", ResponseCache())
    calls = []
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: calls.append(kw) or long_reply(150))
    first = client.post("/ask", json={"prompt": "hi", "cache": "use", "soft_output_limit": 100})
    other_limit = client.post("/ask", json={"prompt": "hi", "cache": "use", "soft_output_limit": 500})
    same_limit = client.post("/ask", json={"prompt": "hi", "cache": "use", "soft_output_limit": 100})

    assert [r.json()["cache_status"] for r in (first, other_limit, same_limit)] == ["miss", "miss", "hit"]
    assert len(calls) == 2
    # a hit generates nothing new, so it isn't flagged as going over
    assert first.json()["over_limit"] is True and same_limit.json()["over_limit"] is False
    hit_row = db.fetch_requests(request_id=same_limit.json()["request_id"])[0]
    assert hit_row["over_limit"] is None and hit_row["soft_output_limit"] == 100


def test_soft_limit_goes_after_the_concise_instruction(monkeypatch, client):
    sent = {}
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.update(kw) or ok_reply())

    client.post("/ask", json={"prompt": "hi", "compression": "light", "system": "be nice", "soft_output_limit": 200})

    assert sent["system_instruction"] == f"{pipeline.CONCISE_INSTRUCTION}\n\nbe nice\n\n{main.length_hint(200)}"


def test_context_is_sent_counted_and_included_in_cache_identity(monkeypatch):
    from response_cache import ResponseCache

    monkeypatch.setattr(main, "response_cache", ResponseCache())
    sent = []
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.append(kw) or ok_reply())
    first = pipeline.Prompt("question", "system", (pipeline.Chunk("first content", "a.txt"),))
    second = pipeline.Prompt("question", "system", (pipeline.Chunk("different content", "a.txt"),))
    for prompt in (first, second, first):
        record = db.RequestRecord(model=main.MODEL)
        main._answer(record, prompt, (), "use")
    assert [request["input"] for request in sent] == [first.render(), second.render()]
    rows = db.fetch_requests()
    assert [row["cache_status"] for row in rows] == ["miss", "miss", "hit"]
    assert rows[0]["input_tokens_raw"] == len(first.render().split()) + 1


def test_equal_rendered_text_with_different_chunk_boundaries_does_not_share_cache(monkeypatch):
    from response_cache import ResponseCache

    monkeypatch.setattr(main, "response_cache", ResponseCache())
    monkeypatch.setattr(main.model_package.tokenizer, "count", len)
    sent = []
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.append(kw) or ok_reply())
    opening = "```python\nx    =    1"
    closing = "```"
    first = pipeline.Prompt("question", context=(pipeline.Chunk(opening + "\n\n" + closing),))
    second = pipeline.Prompt("question", context=(pipeline.Chunk(opening), pipeline.Chunk(closing)))
    assert first.render() == second.render()
    for prompt in (first, second):
        main._answer(db.RequestRecord(model=main.MODEL), prompt, ("code",), "use")
    assert len(sent) == 2
    assert sent[0]["input"] != sent[1]["input"]
    assert [row["cache_status"] for row in db.fetch_requests()] == ["miss", "miss"]


# ---------------------------------------------------------------- knowledge base


@pytest.fixture
def fake_retrieve(monkeypatch):
    """Retrieval without the embedding model or a built index. Records each call."""
    calls = []

    def retrieve(question, k, strategy):
        calls.append((question, k, strategy))
        return [{"id": f"page.md#{i}", "text": f"{strategy} chunk {i}"} for i in range(1, k + 1)]

    monkeypatch.setattr(main, "retrieve", retrieve)
    return calls


def test_kb_is_off_by_default(monkeypatch, client, fake_retrieve):
    sent = {}
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.update(kw) or ok_reply())

    response = client.post("/ask", json={"prompt": "hi"})

    assert response.json()["kb_strategy"] is None
    assert fake_retrieve == []
    assert sent["input"] == "hi"
    assert db.fetch_requests()[0]["kb_strategy"] is None


def test_kb_adds_default_strategy_chunks_before_the_prompt(monkeypatch, client, fake_retrieve):
    sent = {}
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: sent.update(kw) or ok_reply())

    response = client.post("/ask", json={"prompt": "how do I read a query param?", "kb": True})

    assert response.status_code == 200
    assert response.json()["kb_strategy"] == main.DEFAULT_KB_STRATEGY
    assert fake_retrieve == [("how do I read a query param?", main.KB_TOP_K, main.DEFAULT_KB_STRATEGY)]
    assert sent["input"].startswith(f"Context:\n[page.md#1]\n{main.DEFAULT_KB_STRATEGY} chunk 1")
    assert sent["input"].endswith("Question:\nhow do I read a query param?")
    row = db.fetch_requests()[0]
    assert row["kb_strategy"] == main.DEFAULT_KB_STRATEGY
    assert row["latency_kb_ms"] >= 0
    assert row["input_tokens_raw"] == len(sent["input"].split())  # the chunks are counted


def test_kb_strategy_picks_another_strategy(monkeypatch, client, fake_retrieve):
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    response = client.post("/ask", json={"prompt": "hi", "kb_strategy": "sliding"})

    assert response.json()["kb_strategy"] == "sliding"
    assert [strategy for _, _, strategy in fake_retrieve] == ["sliding"]


def test_post_ask_rejects_unknown_kb_strategy(client, fake_retrieve):
    response = client.post("/ask", json={"prompt": "hi", "kb_strategy": "nope"})
    assert response.status_code == 422
    assert fake_retrieve == []


def test_missing_kb_index_fails_and_is_saved(monkeypatch, client):
    def no_index(question, k, strategy):
        raise FileNotFoundError("no index")

    monkeypatch.setattr(main, "retrieve", no_index)
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: pytest.fail("Gemini was called"))

    response = client.post("/ask", json={"prompt": "hi", "kb": True})

    assert response.status_code == 500
    row = db.fetch_requests()[0]
    assert row["status"] == db.STATUS_INTERNAL_ERROR
    assert row["kb_strategy"] == main.DEFAULT_KB_STRATEGY


@pytest.mark.parametrize("enabled, cache, expected", [
    (True, "use", "miss"), (True, "refresh", "refresh"), (True, "off", "off"), (False, "use", "disabled"),
])
def test_failure_before_the_cache_lookup_keeps_the_cache_status(monkeypatch, client, enabled, cache, expected):
    """"disabled" means the server's caches are off, not that the request failed before the lookup."""
    from response_cache import ResponseCache

    def no_index(question, k, strategy):
        raise FileNotFoundError("no index")

    monkeypatch.setattr(main, "response_cache", ResponseCache(enabled=enabled))
    monkeypatch.setattr(main, "retrieve", no_index)

    client.post("/ask", json={"prompt": "hi", "kb": True, "cache": cache})

    assert db.fetch_requests()[0]["cache_status"] == expected


def test_kb_strategy_is_part_of_the_cache_identity(monkeypatch, client, fake_retrieve):
    from response_cache import ResponseCache

    monkeypatch.setattr(main, "response_cache", ResponseCache())
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    statuses = [
        client.post("/ask", json={"prompt": "hi", "cache": "use", **options}).json()["cache_status"]
        for options in ({"kb": True}, {"kb_strategy": "token"}, {}, {"kb": True})
    ]

    assert statuses == ["miss", "miss", "miss", "hit"]


# ---------------------------------------------------------------- db migration


def test_init_db_adds_new_columns_to_an_old_db(tmp_path):
    path = tmp_path / "old.db"
    old_columns = {k: v for k, v in db.COLUMNS.items() if k not in (
        "compression", "latency_compress_ms", "compression_version", "cache_status",
    )}
    with sqlite3.connect(path) as conn:
        conn.execute(f"CREATE TABLE requests ({', '.join(f'{k} {v}' for k, v in old_columns.items())})")
        conn.execute("INSERT INTO requests (request_id, timestamp, status) VALUES ('old', '2026-10-01T00:00:00+00:00', 'ok')")
    db.init_db(path)

    db.insert_request(db.RequestRecord(status=db.STATUS_OK, compression="none", latency_compress_ms=0.1,
                                       compression_version="1", cache_status="hit"), path)

    rows = db.fetch_requests(path)
    assert [r["compression"] for r in rows] == [None, "none"]
    assert [r["cache_status"] for r in rows] == [None, "hit"]
    assert [r["compression_version"] for r in rows] == [None, "1"]

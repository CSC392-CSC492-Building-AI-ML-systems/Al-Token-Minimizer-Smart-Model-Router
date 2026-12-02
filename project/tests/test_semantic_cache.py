"""Check how /ask uses the semantic cache. Redis and the embedding model are
faked (see conftest.py), so this runs without Docker.

Run from the project folder:
    uv run --with pytest pytest tests/test_semantic_cache.py -v
"""

import asyncio
import os
import socket
import threading
import time
from types import SimpleNamespace

import pytest
import redis
import redisvl.extensions.cache.llm
from redisvl.exceptions import RedisSearchError, RedisVLError
from redisvl.utils.vectorize import CustomVectorizer

os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")  # main.py needs one at import

from fastapi.testclient import TestClient  # noqa: E402

import db  # noqa: E402
import main  # noqa: E402
from cache import semantic  # noqa: E402
from compressor.pipeline import Chunk, Prompt  # noqa: E402
from response_cache import ResponseCache  # noqa: E402

# conftest swaps these for fakes in every test
real_lookup, real_store, real_warm_up = semantic.lookup, semantic.store, semantic.warm_up


@pytest.fixture(autouse=True)
def temp_db(monkeypatch, tmp_path):
    monkeypatch.setenv("TELEMETRY_DB_PATH", str(tmp_path / "test.db"))
    db.init_db()


@pytest.fixture(autouse=True)
def semantic_cache_on(monkeypatch):
    monkeypatch.setattr(main, "SEMANTIC_CACHE_ENABLED", True)  # conftest turns it off for the other tests


@pytest.fixture(autouse=True)
def empty_exact_cache(monkeypatch):
    """A new exact cache per test, so an earlier test's answer isn't an exact hit here."""
    monkeypatch.setattr(main, "response_cache", ResponseCache())


@pytest.fixture(autouse=True)
def fake_token_counter(monkeypatch):
    monkeypatch.setattr(main.model_package.tokenizer, "count", lambda text: len(text.split()))


@pytest.fixture(autouse=True)
def redis_answered(monkeypatch):
    """Forget a Redis failure from an earlier test, which would skip Redis in this one."""
    monkeypatch.setattr(semantic, "_retry_at", 0.0)


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


@pytest.fixture
def stored(monkeypatch):
    """Records every semantic.store call as (prompt text, settings, answer)."""
    calls = []
    monkeypatch.setattr(
        semantic, "store", lambda prompt, model, settings, answer: calls.append((prompt.text, settings, answer))
    )
    return calls


def ok_reply(text="from gemini"):
    usage = SimpleNamespace(
        total_input_tokens=12, total_output_tokens=3, total_thought_tokens=0, total_cached_tokens=None, total_tokens=15
    )
    return SimpleNamespace(id="v1_abc", status="completed", model=main.MODEL, output_text=text, errors=None, usage=usage)


def test_a_hit_answers_without_calling_gemini(monkeypatch, client, stored):
    monkeypatch.setattr(semantic, "lookup", lambda prompt, model, settings: "from cache")
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: pytest.fail("Gemini was called"))

    response = client.post("/ask", json={"prompt": "hello", "cache": "use"})

    assert response.status_code == 200
    assert response.json()["text"] == "from cache"
    assert response.json()["cache_status"] == "hit"
    assert response.json()["cache_hit"] == "semantic"
    [row] = db.fetch_requests(request_id=response.json()["request_id"])
    assert row["cache_status"] == "hit"
    assert row["cache_hit"] == "semantic"
    assert row["status"] == db.STATUS_OK
    assert row["latency_cache_ms"] >= 0
    assert row["total_tokens"] == 0  # nothing new was used upstream
    assert stored == []  # already in the cache


def test_a_miss_asks_gemini_and_stores_the_answer(monkeypatch, client, stored):
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    response = client.post("/ask", json={"prompt": "hello", "cache": "use"})

    assert response.json()["text"] == "from gemini"
    assert [(text, answer) for text, _, answer in stored] == [("hello", "from gemini")]
    [row] = db.fetch_requests(request_id=response.json()["request_id"])
    assert row["cache_status"] == "miss"
    assert row["cache_hit"] is None


def test_the_reply_does_not_wait_for_the_semantic_cache_store(monkeypatch):
    # A store embeds the question and writes to Redis, up to 1 s on a slow Redis
    events = []

    async def app(scope, receive, send):
        async def send_and_note(message):
            if message["type"] == "http.response.body" and not message.get("more_body"):
                events.append("reply sent")
            await send(message)

        await main.app(scope, receive, send_and_note)

    monkeypatch.setattr(
        semantic, "store", lambda prompt, model, settings, answer: events.append(("stored", answer, db.fetch_requests()))
    )
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    response = TestClient(app).post("/ask", json={"prompt": "hello", "cache": "use"})

    assert response.json()["text"] == "from gemini"
    assert events[0] == "reply sent"
    [(_, answer, [row])] = events[1:]  # the request's row was saved before the store
    assert answer == "from gemini"
    assert row["request_id"] == response.json()["request_id"]
    assert row["cache_status"] == "miss"


def test_an_exact_hit_skips_the_semantic_cache(monkeypatch, client, stored):
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())
    client.post("/ask", json={"prompt": "hello", "cache": "use"})  # fills the exact cache
    monkeypatch.setattr(semantic, "lookup", lambda *args: pytest.fail("semantic cache was checked"))

    response = client.post("/ask", json={"prompt": "hello", "cache": "use"})

    assert response.json()["cache_hit"] == "exact"
    [row] = db.fetch_requests(request_id=response.json()["request_id"])
    assert row["cache_hit"] == "exact"
    assert row["latency_cache_ms"] is None


def test_the_cache_gets_the_prompt_from_before_compression(monkeypatch, client, stored):
    monkeypatch.setitem(main.pipeline.STAGES, "shout", lambda p: Prompt(p.text.upper(), p.system))
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    client.post("/ask", json={"prompt": "hello", "stages": ["shout"], "cache": "use"})

    assert [text for text, _, _ in stored] == ["hello"]


def test_stages_and_output_limit_change_the_settings(monkeypatch, client, stored):
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    for body in ({}, {"stages": ["passthrough"]}, {"soft_output_limit": 100}):
        client.post("/ask", json={"prompt": "hello", "cache": "use", **body})

    settings = [settings for _, settings, _ in stored]
    assert len(set(settings)) == 3


def test_a_failed_reply_is_not_stored(monkeypatch, client, stored):
    failed = ok_reply()
    failed.status = "failed"
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: failed)

    client.post("/ask", json={"prompt": "hello", "cache": "use"})

    assert stored == []


def test_cache_off_skips_the_cache(monkeypatch, client, stored):
    monkeypatch.setattr(semantic, "lookup", lambda *args: pytest.fail("cache was checked"))
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    response = client.post("/ask", json={"prompt": "hello", "cache": "off"})

    assert response.json()["text"] == "from gemini"
    assert stored == []


def test_refresh_asks_gemini_and_stores_the_new_answer(monkeypatch, client, stored):
    monkeypatch.setattr(semantic, "lookup", lambda *args: pytest.fail("cache was checked"))
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    client.post("/ask", json={"prompt": "hello", "cache": "refresh"})

    assert [(text, answer) for text, _, answer in stored] == [("hello", "from gemini")]


def test_semantic_cache_enabled_false_skips_it(monkeypatch, client, stored):
    monkeypatch.setattr(main, "SEMANTIC_CACHE_ENABLED", False)
    monkeypatch.setattr(semantic, "lookup", lambda *args: pytest.fail("cache was checked"))
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    response = client.post("/ask", json={"prompt": "hello", "cache": "use"})

    assert response.json()["cache_status"] == "miss"  # the exact cache still ran
    assert stored == []


def test_semantic_cache_works_with_the_exact_cache_off(monkeypatch, client, stored):
    monkeypatch.setattr(main, "response_cache", ResponseCache(enabled=False))
    monkeypatch.setattr(semantic, "lookup", lambda prompt, model, settings: "from cache")

    response = client.post("/ask", json={"prompt": "hello", "cache": "use"})

    assert response.json()["text"] == "from cache"
    [row] = db.fetch_requests(request_id=response.json()["request_id"])
    assert row["cache_hit"] == "semantic"


def test_both_off_is_disabled(monkeypatch, client, stored):
    monkeypatch.setattr(main, "response_cache", ResponseCache(enabled=False))
    monkeypatch.setattr(main, "SEMANTIC_CACHE_ENABLED", False)
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    response = client.post("/ask", json={"prompt": "hello", "cache": "use"})

    assert response.json()["cache_status"] == "disabled"


def test_startup_skips_the_model_when_the_semantic_cache_is_off(monkeypatch):
    monkeypatch.setattr(main, "SEMANTIC_CACHE_ENABLED", False)
    monkeypatch.setattr(semantic, "warm_up", lambda: pytest.fail("model was loaded"))

    with TestClient(main.app):
        pass


def test_a_broken_cache_still_answers(monkeypatch, client):
    def redis_down(*args):
        raise ConnectionError("Redis is not running")

    monkeypatch.setattr(semantic, "lookup", redis_down)
    monkeypatch.setattr(semantic, "store", redis_down)
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    response = client.post("/ask", json={"prompt": "hello", "cache": "use"})

    assert response.status_code == 200
    assert response.json()["text"] == "from gemini"


# ---------------------------------------------------------------- lookup and store


class FakeModel:
    """Reads text like bge-small: start and end marks around the words, no
    letter case or whitespace, and at most max_seq_length tokens."""

    max_seq_length = 512

    def tokenizer(self, text, truncation=False, max_length=None):
        ids = ["[CLS]", *text.lower().split(), "[SEP]"]
        if truncation and len(ids) > max_length:
            ids = ids[: max_length - 1] + ["[SEP]"]
        return {"input_ids": ids}


class FakeIndex:
    def __init__(self):
        self.made = True

    def exists(self):
        return self.made

    def create(self):
        self.made = True


class FakeRedisCache:
    """Stands in for redisvl's SemanticCache: a check finds the num_results
    newest entries in the scope, as if they all meant the same."""

    def __init__(self):
        self.entries = []
        self.ttls = []  # the ttl each store passed
        self.index = FakeIndex()

    def check(self, prompt, filter_expression=None, num_results=1, **kwargs):
        if not self.index.made:
            raise RedisSearchError("Error while searching: semantic_cache: no such index")
        scope = str(filter_expression)
        return [
            {"prompt": text, "response": response, "vector_distance": "0"}
            for text, response, filters in reversed(self.entries) if filters["scope"] in scope
        ][:num_results]

    def store(self, prompt, response, filters=None, **kwargs):
        self.entries.append((prompt, response, filters))
        self.ttls.append(kwargs.get("ttl"))


@pytest.fixture
def redis_cache(monkeypatch):
    cache = FakeRedisCache()
    monkeypatch.setattr(semantic, "_cache", cache)
    monkeypatch.setattr(semantic, "_vectorizer", SimpleNamespace(_client=FakeModel(), embed=lambda text: [1.0]))
    return cache


def test_a_stored_answer_is_found(redis_cache):
    real_store(Prompt("How do I reset my password?"), "m", "", "the answer")

    assert real_lookup(Prompt("how can I reset my password"), "m") == "the answer"
    assert real_lookup(Prompt("How do I reset my password?"), "other model") is None


@pytest.mark.parametrize(
    "then",
    [
        "In SQL, how do I select the users whose created_at < updated_at?",
        "In SQL, how do I select the users whose created_at >= updated_at?",
        "In SQL, how do I select the users whose created_at != updated_at?",
    ],
)
def test_a_question_with_other_operators_is_a_miss(redis_cache, then):
    # No number here, so only the operators tell these apart: bge-small puts
    # them 0.002 to 0.015 from the stored question, closer than most rewordings
    real_store(Prompt("In SQL, how do I select the users whose created_at > updated_at?"), "m", "", "the answer")

    assert real_lookup(Prompt(then), "m") is None
    assert real_lookup(Prompt("How do I select, in SQL, the users whose created_at > updated_at?"), "m") == "the answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # bge-small puts these 0.009 to 0.042 apart, about as close as rewordings
        ("What is 17 + 25? Reply with only the number.", "What is 17 * 25? Reply with only the number."),
        ("What is 17 + 25? Reply with only the number.", "What is 17 + 26? Reply with only the number."),
        ("What is (2 + 3) * 4? Reply with only the number.", "What is 2 + 3 * 4? Reply with only the number."),
        ("Should the limit be at least 10?", "Should the limit be at most 10?"),
        ("Should the timeout be greater than 0?", "Should the timeout be less than 0?"),
        ("Is 17 bigger than 25?", "Is 17 smaller than 25?"),
        ("Should the limit be at least ten?", "Should the limit be at most ten?"),
        ("Should the limit be at least ½?", "Should the limit be at most ½?"),
        ("Should the limit be at least thirty?", "Should the limit be at most thirty?"),
        ("Should a page show at least a hundred rows?", "Should a page show at most a hundred rows?"),
        ("Should the limit be at least Ten?", "Should the limit be at most Ten?"),
        # in inline code too, also in a name
        ("Should the limit be at least `10`?", "Should the limit be at most `10`?"),
        ("Should `max_length` be greater than `0`?", "Should `max_length` be less than `0`?"),
        ("Should I set `limit=10` or higher?", "Should I set `limit=10` or lower?"),
        ("Is `int32` bigger than `int64`?", "Is `int32` smaller than `int64`?"),
        # a rewording that keeps the number misses too
        ("What is 17 + 25? Reply with only the number.", "What's 17 + 25? Reply with just the number."),
    ],
)
def test_a_question_with_a_number_has_to_be_the_same_exactly(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the first answer")

    assert real_lookup(Prompt(then), "m") is None
    assert real_lookup(Prompt(asked), "m") == "the first answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # bge-small puts these 0.007 to 0.038 apart, under the 0.04 threshold
        ("What is (x + y) * z?", "What is x + y * z?"),
        ("What is (x + y) * z?", "What is x + (y * z)?"),
        ("What does print((a, b)) output?", "What does print(a, b) output?"),
        ("In Python, what is x[i][j]?", "In Python, what is x[i, j]?"),
        ("What does d[key] return in Python?", "What does d(key) return in Python?"),
        ("In Python, what is x[:n]?", "In Python, what is x[::n]?"),
        ("In numpy, what does x[a:b] select?", "In numpy, what does x[a,b] select?"),
        ("In this proof, does a ≤ b follow from the lemma?", "In this proof, does a ≥ b follow from the lemma?"),
        ("Is a · b the dot product of a and b?", "Is a × b the dot product of a and b?"),
        ("What is (x plus y) times z?", "What is x plus y times z?"),
        ("Simplify x plus x. Reply with only the result.", "Simplify x times x. Reply with only the result."),
        ("Simplify x PLUS x. Reply with only the result.", "Simplify x TIMES x. Reply with only the result."),
        ("Simplify x divided by x. Reply with only the result.", "Simplify x multiplied by x. Reply with only the result."),
    ],
)
def test_brackets_math_symbols_and_operator_words_have_to_be_the_same_too(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the first answer")

    assert real_lookup(Prompt(then), "m") is None
    assert real_lookup(Prompt(asked), "m") == "the first answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # bge-small puts these 0.002 to 0.009 apart, closer than most rewordings
        ("What does print('x') output?", "What does print(x) output?"),
        ('What does print("x") output in Python?', "What does print(x) output in Python?"),
        ("What is the type of 'True' in Python?", "What is the type of True in Python?"),
        ("In C, what does sizeof('a') return?", 'In C, what does sizeof("a") return?'),
    ],
)
def test_quote_marks_have_to_be_the_same_too(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the first answer")

    assert real_lookup(Prompt(then), "m") is None
    assert real_lookup(Prompt(asked), "m") == "the first answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # bge-small puts these 0.009 to 0.032 apart, under the 0.04 threshold
        ("How do I check if a list is empty?", "How do I check if a list is not empty?"),
        ("How do I check if a list is empty?", "How do I check if a list is NOT empty?"),
        ("How do I check if a value is null?", "How do I check if a value is not null?"),
        ("How do I check if a key exists in a dict?", "How do I check if a key doesn't exist in a dict?"),
        ("How do I check if a key exists in a dict?", "How do I check if a key doesn’t exist in a dict?"),
        ("Can I call an async function from sync code?", "Can't I call an async function from sync code?"),
        ("Is there a limit on the request size?", "Is there no limit on the request size?"),
        ("Does the client ever retry a request?", "Does the client never retry a request?"),
        ("Does the endpoint return anything?", "Does the endpoint return nothing?"),
    ],
)
def test_a_question_with_another_number_of_negations_is_a_miss(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the first answer")

    assert real_lookup(Prompt(then), "m") is None
    assert real_lookup(Prompt(asked), "m") == "the first answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # bge-small puts these 0.002 to 0.036 apart, closer than most rewordings
        ("How do I convert a dict to a JSON string?", "How do I convert a JSON string to a dict?"),
        ("Is Python faster than Java?", "Is Java faster than Python?"),
        ("Is Python faster than Java?", "is java faster than python?"),
        ("How do I copy files from my laptop to a server?", "How do I copy files from a server to my laptop?"),
        ("How do I merge main into my branch?", "How do I merge my branch into main?"),
        # around a word both have more than once, and a and an alike
        ("Is a dict a mapping?", "Is a mapping a dict?"),
        ("Is a list a sequence in Python?", "Is a sequence a list in Python?"),
        ("Is an int a float in Python?", "Is a float an int in Python?"),
        ("Is a str an iterable in Python?", "Is an iterable a str in Python?"),
        # one-letter names, also a and i, which are free words otherwise
        ("Is a greater than b?", "Is b greater than a?"),
        ("Should i be less than j in this loop?", "Should j be less than i in this loop?"),
        ("Is i bigger than n here?", "Is n bigger than i here?"),
        ("Is a greater than i?", "Is i greater than a?"),
        ("Does a divide b evenly?", "Does b evenly divide a?"),
        ("Is a less than b and less than c?", "Is b less than a and less than c?"),
    ],
)
def test_a_question_with_two_words_swapped_is_a_miss(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the first answer")

    assert real_lookup(Prompt(then), "m") is None
    assert real_lookup(Prompt(asked), "m") == "the first answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # bge-small puts these 0.015 to 0.030 apart, under the 0.04 threshold
        ("Is FastAPI thread safe?", "Is FastAPI thread unsafe?"),
        ("Is FastAPI thread unsafe?", "Is FastAPI thread safe?"),
        ("Is FastAPI thread safe?", "Is FastAPI thread UNSAFE?"),
        ("Is it possible to cancel a running asyncio task?", "Is it impossible to cancel a running asyncio task?"),
        ("Is this regex valid?", "Is this regex invalid?"),
        ("Is this move legal in chess?", "Is this move illegal in chess?"),
    ],
)
def test_a_word_against_the_same_word_with_a_negative_prefix_is_a_miss(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the first answer")

    assert real_lookup(Prompt(then), "m") is None
    assert real_lookup(Prompt(asked), "m") == "the first answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # bge-small puts these 0.001 to 0.018 apart, closer than most rewordings
        ("How do I find files modified today and owned by root?", "How do I find files modified today or owned by root?"),
        ("How do I find files modified today or owned by root?", "How do I find files modified today and owned by root?"),
        (
            "In SQL, how do I select users who are admins and active?",
            "In SQL, how do I select users who are admins or active?",
        ),
        (
            "In SQL, how do I select users who are admins or active?",
            "In SQL, how do I select users who are admins and active?",
        ),
        ("What does True and False return in Python?", "What does True or False return in Python?"),
        ("What does True or False return in Python?", "What does True and False return in Python?"),
        ("How do I grep for lines that match foo and bar?", "How do I grep for lines that match foo or bar?"),
        ("How do I grep for lines that match foo or bar?", "How do I grep for lines that match foo and bar?"),
        # in capitals too
        (
            "How do I filter rows where status is paid AND region is EU?",
            "How do I filter rows where status is paid OR region is EU?",
        ),
        # also with another and, which leaves one more and and one fewer or
        (
            "How do I find files modified today or owned by root and delete them?",
            "How do I find files modified today and owned by root and delete them?",
        ),
        # an and and an or that trade places are two words swapped
        (
            "In SQL, how do I select users who are admins or active and verified?",
            "In SQL, how do I select users who are admins and active or verified?",
        ),
        # a choice reworded with and for or asks the same, but is turned away too
        # (0.020), as the README says
        ("Should I use tabs or spaces in Python?", "Tabs and spaces in Python: which should I use?"),
    ],
)
def test_a_question_with_and_for_or_is_a_miss(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the first answer")

    assert real_lookup(Prompt(then), "m") is None
    assert real_lookup(Prompt(asked), "m") == "the first answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # bge-small puts these 0.020 to 0.035 apart, under the 0.04 threshold
        ("How do I sort and dedupe a list?", "How do I dedupe a sorted list?"),
        ("How do I dedupe a sorted list?", "How do I sort and dedupe a list?"),
        ("How do I read and parse a JSON file in Python?", "How do I parse a JSON file in Python?"),
        # and and or are counted as words: handle and error have them only as parts of words
        ("How do I handle a timeout in requests?", "How do I deal with a timeout error in requests?"),
    ],
)
def test_a_rewording_that_adds_or_drops_an_and_still_hits(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the answer")

    assert real_lookup(Prompt(then), "m") == "the answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # cache.evaluate's rewordings that hit at 0.04 with bge-small
        ("How do I reset my password?", "how can I reset my password"),
        ("How do I enable CORS in FastAPI?", "How can I turn on CORS for my FastAPI app?"),
        ("How do I reverse a list in Python?", "What's the way to reverse a Python list?"),
        ("Explain what a Python decorator is.", "What is a decorator in Python?"),
        ("How do I install FastAPI?", "What's the command to install FastAPI?"),
        ("How do I give a query parameter a default value?", "How do I set a default for a query parameter?"),
        # inline code without a number is compared by meaning
        ("In Python, what does `print(x)` print?", "In Python, what does `print(x)` output?"),
        # a colon before a space isn't an operator
        ("In Python: how do I print a list?", "In Python, how do I print a list?"),
        # the same operators in another letter case, or with curly quotes
        ("What is x Plus y?", "what is x plus y"),
        ("What is the type of 'True' in Python?", "What is the type of ‘True’ in Python?"),
        # as many negations, spelled otherwise
        ("Why isn't my test passing?", "Why is my test not passing?"),
        # a word both have, with un in front too, asks the same ("safe or unsafe")
        ("Is FastAPI thread safe?", "Is FastAPI thread safe or unsafe?"),
        # a phrase moved to the front isn't two words swapped
        ("In Python, how do I reverse a list?", "How do I reverse a list in Python?"),
        ("With pip, how do I install FastAPI?", "How do I install FastAPI with pip?"),
        ("In a Python script, how do I reverse a list?", "How do I reverse a list in a Python script?"),
        # nor are I and a in the other order with no word that stays between them
        ("Should I use a dict?", "Is a dict what I should use?"),
        # nor is a question moved to the other side of its code block
        (
            "Briefly explain this function.\n```python\ndef area(r): return r\n```",
            "```python\ndef area(r): return r\n```\nExplain this function briefly.",
        ),
        # a free word may trade places with another, also around the same words
        ("What is FastAPI?", "FastAPI is what?"),
    ],
)
def test_rewordings_still_hit(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the answer")

    assert real_lookup(Prompt(then), "m") == "the answer"


def test_a_question_over_question_tokens_is_not_cached(redis_cache):
    # Well under the 512 tokens bge-small reads, but a paste this long outweighs
    # the question: different questions after the same 150 words were 0.002 apart
    paste = " ".join(f"word{i}" for i in range(100))
    real_store(Prompt(paste + "\nExplain this."), "m", "", "the answer")
    assert redis_cache.entries == []

    then = Prompt(paste + "\nFind the bugs in this.")
    redis_cache.store(paste + "\nExplain this.", "the answer", {"scope": semantic._scope(then, "m")})  # stored before
    assert real_lookup(then, "m") is None


def test_a_question_of_up_to_question_tokens_is_cached(redis_cache):
    words = ["word"] * (semantic.QUESTION_TOKENS - 2)  # QUESTION_TOKENS with the two marks

    real_store(Prompt(" ".join(words)), "m", "", "the answer")
    real_store(Prompt(" ".join(words + ["more"])), "m", "", "another answer")

    assert [answer for _, answer, _ in redis_cache.entries] == ["the answer"]


def test_code_blocks_are_compared_exactly_and_the_rest_by_meaning(redis_cache):
    # The block is left out of the embedding, so it doesn't count toward
    # QUESTION_TOKENS or outweigh the question; an edited one is a miss
    code = "```python\n" + "\n".join(f"total += prices[{i}]" for i in range(100)) + "\n```"
    real_store(Prompt("What does this add up?\n" + code), "m", "", "the answer")

    assert real_lookup(Prompt("What does this add up to?\n\n" + code), "m") == "the answer"
    assert real_lookup(Prompt("What does this add up?\n" + code.replace("[7]", "[8]")), "m") is None


def test_a_prompt_of_only_code_blocks_is_not_cached(redis_cache):
    code = Prompt("```python\nprint(1)\n```")

    real_store(code, "m", "", "the answer")

    assert redis_cache.entries == []
    assert real_lookup(code, "m") is None


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        ("if ok:\n    f()\n    g()", "if ok:\n    f()\ng()"),  # indentation (more than one line, so exact anyway)
        ("What does print('a  b') print?", "What does print('a b') print?"),  # spacing
        ("What does print(True) print?", "What does print(true) print?"),  # letter case
    ],
)
def test_a_question_that_differs_only_where_the_model_cant_see_is_a_miss(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the first answer")

    assert real_lookup(Prompt(then), "m") is None
    assert real_lookup(Prompt(asked), "m") == "the first answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # Another change too, so the model doesn't read them the same, but bge-small
        # puts these 0.002 to 0.039 apart, under the 0.04 threshold
        ("What does tar -C do?", "What does tar -c do"),
        ("What does print(True) print in Python?", "In Python, what does print(true) output?"),
        ("What does git log -S do?", "What does git log -s do"),
        ("What does grep -i do?", "What does the grep -I option do?"),
        ("What does chmod +X do?", "what does chmod +x do"),
        ("What is os.Path in Python?", "In Python, what is os.path?"),
        ("What is my_Var in this script?", "In this script, what is my_var?"),
        ("What does String[] mean in Java?", "In Java, what does string[] mean?"),
        # other symbols before the letters
        (r"What does \d match in a regex?", r"What does \D match in a regex"),
        ("What does %M mean in strftime?", "What does %m mean in strftime"),
        ("What does $HOME contain in bash?", "In bash, what does $home contain?"),
        ("What does @Override do in Java?", "In Java, what does @override do?"),
        ("What does #include do in C?", "In C, what does #Include do?"),
        ("What is _Private in this class?", "In this class, what is _private?"),
        # with an 's
        ("Explain os.Path's role.", "Explain the role os.path plays."),
        ("What is tar -C's argument?", "what is the argument of tar -c"),
        # a word with a hyphen in prose looks like code too, so this rewording is
        # turned away, as the README says
        ("What are the built-in functions in Python?", "Built-in functions in Python: what are they?"),
    ],
)
def test_code_in_another_letter_case_is_a_miss(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the first answer")

    assert real_lookup(Prompt(then), "m") is None
    assert real_lookup(Prompt(asked), "m") == "the first answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # bge-small puts these 0.002 to 0.021 apart, under the 0.04 threshold, with
        # plain words in another case, a phrase moved to the front or an 's reworded
        ("What does tar -C do?", "what does tar -C do"),
        ("In Python, how do I reverse a list?", "how do i reverse a list in python"),
        ("In Python, what does print(x) output?", "What does print(x) output in Python?"),
        ("How do I use os.path.join in Python?", "In Python, how do I use os.path.join?"),
        (r"What does \d match in a regex?", r"In a regex, what does \d match?"),
        ("What does %m mean in strftime?", "In strftime, what does %m mean?"),
        ("What does $HOME contain in bash?", "In bash, what does $HOME contain?"),
        ("What does @Override do in Java?", "In Java, what does @Override do?"),
        ("What does #include do in C?", "In C, what does #include do?"),
        ("Explain os.Path's role.", "Explain the role os.Path plays."),
        ("What is tar -C's argument?", "what is the argument of tar -C"),
        # an apostrophe inside a word isn't code, so isn't can move from the front
        ("Isn't a tuple immutable in Python?", "In Python, isn't a tuple immutable?"),
        # the same two forms of a flag, in another order
        ("What is the difference between tar -C and tar -c?", "How do tar -c and tar -C differ?"),
        # ¿ isn't a symbol of code, and one only at the end of a word doesn't count
        ("¿Cómo invierto una lista en Python?", "En Python, ¿cómo invierto una lista?"),
        ("How do I read a file in C#?", "how to read a file in c#"),
    ],
)
def test_a_rewording_that_keeps_the_letter_case_of_its_code_still_hits(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the answer")

    assert real_lookup(Prompt(then), "m") == "the answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # as above, but reworded too, so the model doesn't read them the same
        (
            "What does this print?\n```python\nfor i in range(3):\n    x = i\n    print(x)\n```",
            "What does this code print?\n```python\nfor i in range(3):\n    x = i\nprint(x)\n```",
        ),
        ("In Python, what does `print(True and x)` print?", "In Python, what does `print(true and x)` output?"),
    ],
)
def test_code_has_to_be_the_same_text_exactly(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the first answer")

    assert real_lookup(Prompt(then), "m") is None
    assert real_lookup(Prompt(asked), "m") == "the first answer"


@pytest.mark.parametrize(
    ("asked", "then"),
    [
        # Text pasted outside a block outweighs the question in the embedding: with
        # bge-small these are 0.029, 0.016 and 0.016 apart, under the 0.04 threshold.
        # None has a number, which would make the text exact by itself
        (
            "def area(r):\n    return math.pi * r * r\n\nWhat does this return?",
            "def area(r):\n    return math.pi * r * r\n\nWhat does this raise?",
        ),
        (
            '{"order": "AB", "status": "shipped", "customer": "Alice"}\nHas this order shipped? Answer yes or no.',
            '{"order": "AB", "status": "cancelled", "customer": "Alice"}\nHas this order shipped? Answer yes or no.',
        ),
        (
            "What does this print?\nfor x in xs:\n    y = x\n    print(y)",
            "What does this code print?\nfor x in xs:\n    y = x\nprint(y)",
        ),
    ],
)
def test_text_of_more_than_one_line_outside_code_blocks_has_to_be_the_same_exactly(redis_cache, asked, then):
    real_store(Prompt(asked), "m", "", "the first answer")

    assert real_lookup(Prompt(then), "m") is None
    assert real_lookup(Prompt(asked), "m") == "the first answer"


def test_a_question_on_one_line_around_code_blocks_is_compared_by_meaning(redis_cache):
    code = "```python\nprint(sum(range(4)))\n```"
    real_store(Prompt(code + "\n\nWhat does this print?\n"), "m", "", "the answer")

    assert real_lookup(Prompt(code + "\nWhat does this print out?"), "m") == "the answer"


def test_each_variant_gets_its_own_answer_when_asked_again(redis_cache):
    # The second is stored after it missed. Both read the same to the model,
    # so Redis can return either one first
    real_store(Prompt("What does print(True) print?"), "m", "", "True")
    real_store(Prompt("What does print(true) print?"), "m", "", "NameError")

    assert real_lookup(Prompt("What does print(True) print?"), "m") == "True"
    assert real_lookup(Prompt("What does print(true) print?"), "m") == "NameError"


def test_the_question_is_stored_as_asked(redis_cache):
    real_store(Prompt("for x in xs:\n    print(x)"), "m", "", "the answer")

    assert [text for text, _, _ in redis_cache.entries] == ["for x in xs:\n    print(x)"]


def test_a_lookup_makes_the_index_again_after_redis_lost_it(redis_cache):
    # Restarting Redis empties it, index included, while the server keeps its
    # cache object. Entries stored since are only hashes until the index is back.
    redis_cache.index.made = False
    real_store(Prompt("How do I reset my password?"), "m", "", "the answer")

    assert real_lookup(Prompt("how can I reset my password"), "m") == "the answer"
    assert redis_cache.index.made


@pytest.mark.parametrize("retrying", [False, True], ids=["while Redis answers", "on the try after a timeout"])
def test_other_search_errors_still_raise(monkeypatch, redis_cache, retrying):
    # Redis answered these, so unlike a timeout they don't make lookups skip
    # it, also when one comes on the try after a timeout
    if retrying:
        monkeypatch.setattr(semantic, "_retry_at", time.monotonic() - 1)  # Redis timed out RETRY_SECONDS ago

    def broken(**kwargs):
        raise RedisSearchError("Error while searching: Syntax error")

    monkeypatch.setattr(redis_cache, "check", broken)

    for _ in range(2):
        with pytest.raises(RedisSearchError):
            real_lookup(Prompt("hello"), "m")


# ---------------------------------------------------------------- Redis not answering


class SilentRedis:
    """Accepts connections and never answers, like a paused Redis container or a
    frozen host. (A closed port fails at once; this makes redis-py wait.)"""

    def __init__(self):
        self.connections = []
        self.closed = False
        self.server = socket.create_server(("127.0.0.1", 0))
        self.server.settimeout(0.05)
        self.url = f"redis://127.0.0.1:{self.server.getsockname()[1]}"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while not self.closed:
            try:
                self.connections.append(self.server.accept()[0])  # kept open, never answered
            except TimeoutError:
                pass
            except OSError:  # closed by close()
                return

    def close(self):
        self.closed = True
        self.server.close()
        for connection in self.connections:
            connection.close()


@pytest.fixture
def real_cache(monkeypatch):
    """The real cache code, its SemanticCache not made yet, and a tiny embedding model."""
    monkeypatch.setattr(semantic, "_cache", None)
    vectorizer = CustomVectorizer(embed=lambda text: [1.0, 0.0])  # SemanticCache takes only redisvl's
    vectorizer._client = FakeModel()
    monkeypatch.setattr(semantic, "_vectorizer", vectorizer)


@pytest.fixture
def silent_redis(monkeypatch, real_cache):
    """REDIS_URL at a SilentRedis, with the real cache code."""
    server = SilentRedis()
    monkeypatch.setenv("REDIS_URL", server.url)
    yield server
    server.close()


@pytest.mark.parametrize(
    "use_redis", [lambda: real_warm_up(), lambda: semantic.list_entries()], ids=["startup", "command line"]
)
def test_startup_and_the_command_line_give_up_soon_on_a_redis_that_does_not_answer(silent_redis, use_redis):
    # redis-py waits 5 s by default for a connection and for each reply
    start = time.perf_counter()
    with pytest.raises(redis.exceptions.TimeoutError):
        use_redis()

    assert time.perf_counter() - start < 2


def test_after_redis_fails_lookups_and_stores_skip_it_then_try_again(monkeypatch, silent_redis):
    monkeypatch.setattr(semantic, "REDIS_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(semantic, "RETRY_SECONDS", 0.5)
    prompt = Prompt("How do I reset my password?")
    with pytest.raises(redis.exceptions.TimeoutError):
        real_warm_up()

    start = time.perf_counter()
    assert real_lookup(prompt, "m") is None
    real_store(prompt, "m", "", "the answer")
    assert time.perf_counter() - start < 0.1  # each used to wait again, on a new connection
    assert len(silent_redis.connections) == 1

    time.sleep(0.6)
    with pytest.raises(redis.exceptions.TimeoutError):
        real_lookup(prompt, "m")  # one call tries again
    assert len(silent_redis.connections) == 2
    real_store(prompt, "m", "", "the answer")
    assert len(silent_redis.connections) == 2


def test_a_redis_that_refuses_connections_is_skipped_too(monkeypatch, real_cache):
    # As when Redis isn't running, which README says the server works without
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
    monkeypatch.setenv("REDIS_URL", f"redis://127.0.0.1:{port}")  # nothing listens there now
    prompt = Prompt("How do I reset my password?")
    with pytest.raises(redis.exceptions.ConnectionError):
        real_warm_up()

    assert real_lookup(prompt, "m") is None  # each used to connect and fail again
    real_store(prompt, "m", "", "the answer")


def timed_out(message):
    """What redisvl raises when Redis doesn't answer in time."""
    error = RedisSearchError(f"Error while searching: {message}")
    error.__cause__ = redis.exceptions.TimeoutError(message)
    return error


def test_redis_that_stops_answering_is_skipped_after_one_wait(monkeypatch, redis_cache):
    monkeypatch.setattr(semantic, "RETRY_SECONDS", 0.5)
    checks, stores, asked_for_index = [], [], []
    real_check, real_cache_store = redis_cache.check, redis_cache.store

    def hung_check(**query):
        checks.append(1)
        raise timed_out("Timeout reading from socket")

    def hung_store(**entry):
        stores.append(1)
        error = RedisVLError("Failed to load data: Timeout reading from socket")
        error.__cause__ = redis.exceptions.TimeoutError("Timeout reading from socket")
        raise error

    monkeypatch.setattr(redis_cache, "check", hung_check)
    monkeypatch.setattr(redis_cache, "store", hung_store)
    monkeypatch.setattr(redis_cache.index, "exists", lambda: asked_for_index.append(1) or True)
    prompt = Prompt("How do I reset my password?")

    with pytest.raises(RedisSearchError):
        real_lookup(prompt, "m")
    assert asked_for_index == []  # that would wait for Redis a second time
    assert real_lookup(prompt, "m") is None
    real_store(prompt, "m", "", "the answer")
    assert (checks, stores) == ([1], [])

    time.sleep(0.6)
    with pytest.raises(RedisVLError):
        real_store(prompt, "m", "", "the answer")  # one call tries again
    assert real_lookup(prompt, "m") is None
    assert (checks, stores) == ([1], [1])

    monkeypatch.setattr(redis_cache, "check", real_check)  # Redis answers again
    monkeypatch.setattr(redis_cache, "store", real_cache_store)
    time.sleep(0.6)
    real_store(prompt, "m", "", "the answer")
    assert real_lookup(Prompt("how can I reset my password"), "m") == "the answer"


def test_one_call_tries_redis_again_while_the_others_skip_it(monkeypatch, redis_cache):
    # Otherwise every request made while Redis is tried again would wait for it too
    monkeypatch.setattr(semantic, "_retry_at", time.monotonic() - 1)  # Redis timed out RETRY_SECONDS ago
    trying, answered = threading.Event(), threading.Event()
    checks = []

    def slow_check(**query):
        checks.append(1)
        if len(checks) == 1:  # the call trying Redis again waits for it
            trying.set()
            answered.wait(5)
        return []

    monkeypatch.setattr(redis_cache, "check", slow_check)
    prompt = Prompt("How do I reset my password?")
    retry = threading.Thread(target=real_lookup, args=(prompt, "m"))
    retry.start()
    assert trying.wait(5)

    assert real_lookup(prompt, "m") is None  # while that one waits
    real_store(prompt, "m", "", "the answer")
    assert (checks, redis_cache.entries) == ([1], [])

    answered.set()
    retry.join()
    real_store(prompt, "m", "", "the answer")  # Redis answered that one, so it's used again
    assert len(redis_cache.entries) == 1


def test_ask_skips_the_semantic_cache_once_redis_has_not_answered(monkeypatch, silent_redis, caplog):
    monkeypatch.setattr(semantic, "REDIS_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(semantic, "lookup", real_lookup)
    monkeypatch.setattr(semantic, "store", real_store)
    monkeypatch.setattr(semantic, "warm_up", real_warm_up)
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    with TestClient(main.app) as client:  # startup logs that requests skip the cache
        start = time.perf_counter()
        for n, cache in enumerate(("use", "refresh", "use")):
            response = client.post("/ask", json={"prompt": f"question {n}", "cache": cache})
            assert response.status_code == 200
        assert time.perf_counter() - start < 0.5  # it was 5 s for each lookup and each store

    assert len(silent_redis.connections) == 1
    assert "requests skip it" in caplog.text


# ---------------------------------------------------------------- scope


def test_scope_ignores_the_question():
    assert semantic._scope(Prompt("a", "sys"), "m") == semantic._scope(Prompt("b", "sys"), "m")


def test_a_cjk_numeral_makes_the_question_exact():
    # "How do I reverse a list in Python?" twice: 一 (one), in 一个 (a), counts as a number
    first, second = Prompt("如何在Python中反转一个列表？"), Prompt("怎样在Python里反转一个列表？")
    assert semantic._scope(first, "m") != semantic._scope(second, "m")
    # without it, the two are compared by meaning
    first, second = Prompt("如何在Python里反转列表？"), Prompt("怎样在Python中反转列表？")
    assert semantic._scope(first, "m") == semantic._scope(second, "m")


@pytest.mark.parametrize(
    "other",
    [
        (Prompt("a", "other sys"), "m"),
        (Prompt("a", "sys"), "other model"),
        (Prompt("a", "sys", (Chunk("a doc"),)), "m"),
        (Prompt("a", "sys"), "m", "other settings"),
    ],
)
def test_scope_changes_with_model_system_chunks_and_settings(other):
    assert semantic._scope(Prompt("a", "sys"), "m") != semantic._scope(*other)


# ---------------------------------------------------------------- startup


def test_startup_warms_up_the_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(semantic, "warm_up", lambda: calls.append(1))

    with TestClient(main.app):  # entering runs the startup code
        pass

    assert calls == [1]


def test_startup_still_works_without_redis(monkeypatch):
    def redis_down():
        raise ConnectionError("Redis is not running")

    monkeypatch.setattr(semantic, "warm_up", redis_down)
    monkeypatch.setattr(main.client.interactions, "create", lambda **kw: ok_reply())

    with TestClient(main.app) as client:
        assert client.post("/ask", json={"prompt": "hello"}).status_code == 200


@pytest.fixture
def redis_running(monkeypatch):
    """The real warm_up at startup, with Redis and the model faked. Returns the
    arguments each SemanticCache was made with."""
    made = []

    class RecordingSemanticCache(FakeRedisCache):
        def __init__(self, **kwargs):
            super().__init__()
            made.append(kwargs)

    monkeypatch.setattr(redisvl.extensions.cache.llm, "SemanticCache", RecordingSemanticCache)
    monkeypatch.setattr(semantic, "_cache", None)
    monkeypatch.setattr(semantic, "_vectorizer", SimpleNamespace(_client=FakeModel(), embed=lambda text: [1.0]))
    monkeypatch.setattr(semantic, "warm_up", real_warm_up)
    monkeypatch.setattr(main, "SEMANTIC_CACHE_ENABLED", True)
    return made


async def start_up():
    async with main.lifespan(main.app):
        pass


def test_startup_makes_the_cache(redis_running):
    asyncio.run(start_up())
    assert len(redis_running) == 1


@pytest.mark.parametrize(
    "name, value",
    [
        ("SEMANTIC_CACHE_TTL_SECONDS", "18000.0"),
        ("SEMANTIC_CACHE_TTL_SECONDS", "5h"),
        ("SEMANTIC_CACHE_TTL_SECONDS", ""),
        ("SEMANTIC_CACHE_TTL_SECONDS", "0"),
        ("SEMANTIC_CACHE_DISTANCE_THRESHOLD", "3"),
        ("SEMANTIC_CACHE_DISTANCE_THRESHOLD", ""),
        ("SEMANTIC_CACHE_DISTANCE_THRESHOLD", "nan"),
    ],
)
def test_a_bad_setting_stops_startup(monkeypatch, redis_running, name, value):
    # Startup goes on without the cache when Redis is down, as it may come up
    # later, but a bad setting stays bad: every lookup or store would fail
    monkeypatch.setenv(name, value)

    with pytest.raises(SystemExit) as exc:
        asyncio.run(start_up())

    assert str(exc.value).startswith(f"{name} must be") and str(exc.value).endswith(f"not {value!r}")
    assert not redis_running


# ---------------------------------------------------------------- settings


def test_ttl_comes_from_env(monkeypatch):
    monkeypatch.setenv("SEMANTIC_CACHE_TTL_SECONDS", "60")
    assert semantic._ttl_seconds() == 60


def test_ttl_defaults_to_5_hours(monkeypatch):
    monkeypatch.delenv("SEMANTIC_CACHE_TTL_SECONDS", raising=False)
    assert semantic._ttl_seconds() == 5 * 60 * 60


def test_entries_last_the_ttl_from_when_they_were_stored(monkeypatch):
    # redisvl's check() renews the cache's own TTL on every entry it finds, so
    # the cache gets none: each store gives its entry the TTL, and hits don't extend it
    made = []

    class RecordingSemanticCache(FakeRedisCache):
        def __init__(self, **kwargs):
            super().__init__()
            made.append(kwargs)

    monkeypatch.setattr(redisvl.extensions.cache.llm, "SemanticCache", RecordingSemanticCache)
    monkeypatch.setattr(semantic, "_cache", None)
    monkeypatch.setattr(semantic, "_vectorizer", SimpleNamespace(_client=FakeModel(), embed=lambda text: [1.0]))
    monkeypatch.setenv("SEMANTIC_CACHE_TTL_SECONDS", "60")

    real_store(Prompt("hello"), "m", "", "the answer")

    assert made[0].get("ttl") is None
    assert semantic._cache.ttls == [60]


def test_ttl_must_be_positive(monkeypatch):
    monkeypatch.setenv("SEMANTIC_CACHE_TTL_SECONDS", "0")
    with pytest.raises(ValueError):
        semantic._ttl_seconds()


def test_distance_threshold_comes_from_env(monkeypatch):
    monkeypatch.setenv("SEMANTIC_CACHE_DISTANCE_THRESHOLD", "0.25")
    assert semantic._distance_threshold() == 0.25


def test_distance_threshold_defaults_to_0_04(monkeypatch):
    # With bge-small, cache.evaluate's look-alikes under 0.04 are opposites no
    # check catches ("Is FastAPI faster than Flask?" and "... slower than
    # Flask?", 0.013); 0.06 adds Python vs JavaScript (0.045), and 0.1 gave 11
    # wrong hits out of 39, README's optional vs required example among them
    monkeypatch.delenv("SEMANTIC_CACHE_DISTANCE_THRESHOLD", raising=False)
    assert semantic._distance_threshold() == 0.04


@pytest.mark.parametrize("value", ["-0.1", "2.5"])
def test_distance_threshold_must_be_between_0_and_2(monkeypatch, value):
    monkeypatch.setenv("SEMANTIC_CACHE_DISTANCE_THRESHOLD", value)
    with pytest.raises(ValueError):
        semantic._distance_threshold()


# ---------------------------------------------------------------- command line


@pytest.mark.parametrize(
    "argv",
    [
        ["list", "--limit", "0"],
        ["list", "--limit", "-1"],
        ["check", "reset password", "--limit", "0"],
        ["check", "reset password", "--limit", "-1"],
    ],
)
def test_the_command_line_turns_away_a_limit_below_1(monkeypatch, capsys, argv):
    # 0 said "The cache is empty." with entries in it, and -1 hid the oldest
    # entry (list) or failed in Redis (check)
    monkeypatch.setattr(semantic, "list_entries", lambda limit=None: pytest.fail("Redis was read"))
    monkeypatch.setattr(semantic, "_get_cache", lambda: pytest.fail("Redis was read"))

    with pytest.raises(SystemExit) as exc:
        semantic.cli(argv)

    assert exc.value.code == 2
    assert "--limit" in capsys.readouterr().err


def test_the_command_line_passes_a_limit_of_1_or_more_on(monkeypatch):
    asked = []
    monkeypatch.setattr(semantic, "list_entries", lambda limit=None: asked.append(limit) or [])
    cache = SimpleNamespace(check=lambda **query: asked.append(query["num_results"]) or [])
    monkeypatch.setattr(semantic, "_get_cache", lambda: cache)

    semantic.cli(["list"])
    semantic.cli(["list", "--limit", "2"])
    semantic.cli(["check", "reset password", "--limit", "1"])
    semantic.cli(["check", "reset password"])

    assert asked == [None, 2, 1, 5]

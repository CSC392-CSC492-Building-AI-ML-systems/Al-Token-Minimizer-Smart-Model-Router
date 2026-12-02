import json
import logging
import multiprocessing
import os
import time
import traceback
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from typing import Annotated, Literal

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from google import genai
from pydantic import AfterValidator, BaseModel, Field, ValidationError, field_validator, model_validator

import db
from cache import semantic
from compressor import pipeline
from compressor.compressor_service import CompressorService
from gemini_parse import MAX_TOKEN_COUNT, UnreadableReply, fill_from_error, fill_from_interaction, reply_text
from kb import manage as kb_manage
from kb.chunk import CHUNKERS, DEFAULT_STRATEGY as DEFAULT_KB_STRATEGY
from kb.retrieve import retrieve
from log_setup import setup_logging
from model_data.model_package import ModelPackage
from model_data.token_counter import GeminiTokenCounter
from response_cache import CachedResponse, ResponseCache, make_cache_key

# uvicorn.config.STARTUP_FAILURE: a worker that exits with it stops uvicorn --workers
STARTUP_FAILURE = 3


@contextmanager
def _stop_on_bad_setting():
    """Make a setting refused in here stop the server, also under uvicorn --workers.

    The error goes out as usual, except in a process multiprocessing started,
    e.g. a uvicorn --workers worker: uvicorn starts a worker that fails with
    any other error again, forever. There the traceback is printed and the
    process exits with STARTUP_FAILURE instead. (Under uvicorn --reload, which
    starts the server that way too, it still waits for a change to the code.)
    """
    try:
        yield
    except Exception:
        if multiprocessing.parent_process() is None:
            raise
        traceback.print_exc()
        raise SystemExit(STARTUP_FAILURE) from None


with _stop_on_bad_setting():
    load_dotenv()  # reads GEMINI_API_KEY from project/.env (not committed)
    setup_logging()  # writes to project/logs/app.log, see log_setup.py
    db.init_db()  # creates telemetry.db + table if they're not there yet
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    """Runs when the server starts: loads the semantic cache's embedding model
    (a few seconds), so the first request doesn't wait for it."""
    if not SEMANTIC_CACHE_ENABLED:
        yield
        return
    try:
        semantic.warm_up()
    except Exception:
        # cache.semantic skips a Redis that didn't connect or answer, and tries it again later
        logger.exception(
            "Semantic cache not ready (is Redis running? docker compose up -d), requests skip it until it is"
        )
    yield


app = FastAPI(lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def _validation_error(request, exc):
    try:
        return await request_validation_exception_handler(request, exc)  # FastAPI's own 422
    except ValueError:  # (UnicodeError is one)
        # That sends the bad input back as UTF-8 JSON, which can't hold half a
        # surrogate pair (e.g. {"prompt": "caf\udce9"}), a body that isn't JSON or
        # UTF-8 (e.g. sent as text/plain) or the NaN and Infinity Python reads in
        # JSON, and the request would fail with a 500. So leave the input out, and
        # let json.dumps escape the rest.
        errors = [{key: value for key, value in error.items() if key != "input"} for error in exc.errors()]
        body = json.dumps({"detail": jsonable_encoder(errors)})
        return Response(body, status_code=422, media_type="application/json")


with _stop_on_bad_setting():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set, copy .env.example to .env and add your key")


# Once the SDK has counted tokens it sends the timeout to Gemini as well, and
# Gemini answers a deadline under 10 seconds with a 400, so every reply would fail.
MIN_TIMEOUT_SECONDS = 10
# A day: far longer than a call should take, and far under the timeouts that can't
# be used at all. A socket can't take one from about 9.2e9 seconds (every call
# failed with an OverflowError), nor ask.py's 5 x the timeout + 60 from about 1.8e9.
MAX_TIMEOUT_SECONDS = 86_400


def _timeout_seconds():
    """GEMINI_TIMEOUT_SECONDS from .env: how long one call to Gemini may take before
    it fails as a timeout (504). Without a limit a call on a dead connection, e.g.
    after the computer slept, would wait forever."""
    seconds = float(os.environ.get("GEMINI_TIMEOUT_SECONDS", "120"))
    if not MIN_TIMEOUT_SECONDS <= seconds <= MAX_TIMEOUT_SECONDS:  # (turns away NaN too)
        raise ValueError(f"GEMINI_TIMEOUT_SECONDS must be from {MIN_TIMEOUT_SECONDS} to {MAX_TIMEOUT_SECONDS} "
                         "seconds (Gemini refuses a shorter deadline)")
    return seconds


with _stop_on_bad_setting():
    GEMINI_TIMEOUT_SECONDS = _timeout_seconds()
client = genai.Client(
    api_key=api_key,
    http_options=genai.types.HttpOptions(
        timeout=int(GEMINI_TIMEOUT_SECONDS * 1000),  # the SDK takes ms
        # No retries: the client gets Gemini's error at once and can try again itself.
        # The SDK would send a reply request that got a 408, 409, 429 or 5xx up to 3
        # more times, each one waiting up to the timeout, and between them as long as
        # a Retry-After header says. attempts=1 means no retries, but google-genai
        # 2.25.0 reads it as one retry for the reply, so only let it retry status 0,
        # which no response has.
        retry_options=genai.types.HttpRetryOptions(attempts=1, http_status_codes=[0]),
    ),
)


def _model():
    """GEMINI_MODEL from .env, gemini-3.5-flash if it isn't there."""
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
    # e.g. GEMINI_MODEL= in .env. The server would start, and then the SDK would
    # refuse every request ("model is required."), each one a 500.
    if not model.strip():
        raise ValueError("GEMINI_MODEL is empty, set a model name or leave it out for gemini-3.5-flash")
    # A byte in the environment that isn't UTF-8 is read as half a surrogate pair
    # ("\udce9"). The server would start, and then the SDK couldn't count tokens
    # for that name, nor the db save it: every request a 500, with no row.
    try:
        model.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("GEMINI_MODEL isn't valid UTF-8") from None
    return model


with _stop_on_bad_setting():
    MODEL = _model()


class _TokenCounter(GeminiTokenCounter):
    """GeminiTokenCounter, but a reply it can't read (e.g. a page from a proxy in
    between, a 200 with no count in it, or a count below 0 or above
    MAX_TOKEN_COUNT) fails as Gemini's error, like the same reply to
    interactions.create does, not as ours."""

    def count(self, text):
        try:
            tokens = super().count(text)
        except (json.JSONDecodeError, ValidationError, TypeError, AttributeError, IndexError) as exc:
            # models.count_tokens reads a 200 reply with json.loads, then into its
            # CountTokensResponse, which refuses e.g. a count that isn't a number.
            # Its reading code breaks on a reply of another shape, e.g. a bare 5 or
            # true, or a count inside an object. We only give it a str, which it
            # always sends, so these come from the reply.
            raise UnreadableReply("the token count reply can't be read", status_code=200) from exc
        except ValueError as exc:
            # json.loads refuses a number of over 4300 digits with a plain ValueError
            # ("Exceeds the limit ... for integer string conversion"), and an error
            # reply that isn't UTF-8 with a UnicodeDecodeError, which the SDK doesn't
            # catch either. Neither says what the HTTP code was. The SDK's other
            # ValueErrors come before sending, e.g. for a model name it won't take,
            # so those are ours.
            if not (isinstance(exc, UnicodeDecodeError) or "integer string conversion" in str(exc)):
                raise
            raise UnreadableReply("the token count reply can't be read") from exc
        if not isinstance(tokens, int):  # e.g. an empty reply, which it reads as {}
            raise UnreadableReply("the token count reply has no count", status_code=200)
        if not 0 <= tokens <= MAX_TOKEN_COUNT:
            raise UnreadableReply("the token count reply's count is out of range", status_code=200)
        return tokens


model_package = ModelPackage(pricing=None, tokenizer=_TokenCounter(client, model=MODEL))
# soft_output_limit when the client doesn't send one. The limit is an opt-in
# add-on: off by default, so compression "none" stays an unchanged prompt. When
# a client sends one, the prompt asks Gemini to aim for that many output tokens
# (thinking not included). Nothing is cut off, a reply that goes over is only
# flagged (see _call_gemini).
DEFAULT_SOFT_OUTPUT_LIMIT = None
# Far above any reply. Much bigger numbers don't fit the db's integer column,
# and the request would be answered without a telemetry row.
MAX_SOFT_OUTPUT_LIMIT = 1_000_000
with _stop_on_bad_setting():
    DEFAULT_COMPRESSION = pipeline.validate_pipeline(os.environ.get("COMPRESSION_LEVEL", pipeline.DEFAULT_PIPELINE))
# How many knowledge-base chunks go before the prompt when a request asks for them.
KB_TOP_K = 3


def _env_bool(name, default):
    value = os.environ.get(name, str(default)).lower()
    if value not in ("true", "false", "1", "0"):
        raise ValueError(f"{name} must be true, false, 1, or 0")
    return value in ("true", "1")


# CACHE_ENABLED=false turns off both caches; EXACT_CACHE_ENABLED and
# SEMANTIC_CACHE_ENABLED turn off one each.
with _stop_on_bad_setting():
    CACHE_ENABLED = _env_bool("CACHE_ENABLED", True)
    SEMANTIC_CACHE_ENABLED = CACHE_ENABLED and _env_bool("SEMANTIC_CACHE_ENABLED", True)
    response_cache = ResponseCache(
        enabled=CACHE_ENABLED and _env_bool("EXACT_CACHE_ENABLED", True),
        max_entries=int(os.environ.get("CACHE_MAX_ENTRIES", "256")),
        ttl_seconds=float(os.environ.get("CACHE_TTL_SECONDS", "300")),
    )


def _ms_since(start):
    return (time.perf_counter() - start) * 1000


def _unicode(text: str) -> str:
    # JSON can escape half of a surrogate pair on its own ("\udce9", which is what
    # Python reads a non-UTF-8 byte as in a C locale). Gemini and the embedding
    # model can't take that, so it would fail as a 502 or 500.
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("the text isn't valid Unicode") from None
    return text


def _not_blank(prompt: str) -> str:
    if not prompt.strip():
        raise ValueError("the prompt is empty")
    return prompt


# Request checks: a 422 before anything is sent to Gemini or saved
UnicodeText =Annotated[str, AfterValidator(_unicode)]
PromptText = Annotated[UnicodeText, AfterValidator(_not_blank)]
SoftOutputLimit = Annotated[int | None, Field(gt=0, le=MAX_SOFT_OUTPUT_LIMIT)]


# NOTE ON KEEPING TRACK OF STUFF TO WRITE TO THE DB:co to keep track of all the different fields before writing to the sqlite for a
# specific request, use the RequestRecord object (not sure if it's worth having
# this, maybe just a dict is enough?). it's one record per request, save it once
# at the end, even if the request failed:
#   record = db.RequestRecord(endpoint="/ask", model="gemini-3.5-flash")
#   record.input_tokens_raw = 120
#   record.status = db.STATUS_OK 
#   .........
#   db.insert_request(record) <-- this actually saves to the sqlite
@app.get("/ask")
def ask(
    prompt: Annotated[PromptText, Query()],
    soft_output_limit: Annotated[SoftOutputLimit, Query()] = DEFAULT_SOFT_OUTPUT_LIMIT,
):
    record = db.RequestRecord(endpoint="/ask", model=MODEL)
    try:
        text = _answer(
            record, pipeline.Prompt(prompt), pipeline.resolve_stages(DEFAULT_COMPRESSION),
            soft_output_limit=soft_output_limit,
        )
    except Exception:
        raise _request_error(record) from None
    return {"text": text}


class AskRequest(BaseModel):
    prompt: PromptText
    system: UnicodeText | None = None  # sent as Gemini's system_instruction
    # Presets are shortcuts for ordered stages; callers can choose either form.
    compression: str | None = None
    stages: list[str] | None = None
    cache: Literal["off", "use", "refresh"] = "off"
    # reply length in output tokens the model is asked to stay under. Leave it out
    # (or null) for no limit
    soft_output_limit: SoftOutputLimit = DEFAULT_SOFT_OUTPUT_LIMIT
    # Knowledge-base chunks before the prompt, off unless asked for. kb uses the
    # default chunking strategy; naming one in kb_strategy turns kb on too.
    kb: bool = False
    kb_strategy: str | None = None

    @field_validator("kb_strategy")
    @classmethod
    def _known_kb_strategy(cls, name):
        if name is not None and name not in CHUNKERS:
            raise ValueError(f"unknown kb strategy {name!r}, expected one of {sorted(CHUNKERS)}")
        return name

    @field_validator("compression")
    @classmethod
    def _known_pipeline(cls, name):
        return pipeline.validate_pipeline(name) if name is not None else None

    @field_validator("stages")
    @classmethod
    def _known_stages(cls, names):
        if names is not None:
            pipeline.resolve_stages(names)
        return names

    @model_validator(mode="after")
    def _one_configuration(self):
        if self.compression is not None and self.stages is not None:
            raise ValueError("choose either compression or stages, not both")
        return self

    def selected_stages(self):
        return pipeline.resolve_stages(
            self.stages if self.stages is not None else self.compression or DEFAULT_COMPRESSION
        )

    def selected_kb_strategy(self):
        """The chunking strategy to retrieve with, or None for no knowledge base."""
        return self.kb_strategy or (DEFAULT_KB_STRATEGY if self.kb else None)


# HTTP code POST /ask answers with when the request fails, by db status.
# 429 is passed through as is, so a caller (like the benchmark) knows to slow down.
_HTTP_FOR_STATUS = {
    db.STATUS_UPSTREAM_ERROR: 502,
    db.STATUS_CONNECTION_ERROR: 502,
    db.STATUS_NOT_COMPLETED: 502,
    db.STATUS_TIMEOUT: 504,
    db.STATUS_INTERNAL_ERROR: 500,
}


def _request_error(record):
    """Sanitized failures for both HTTP entry points, without provider messages."""
    code = 429 if record.http_status == 429 else _HTTP_FOR_STATUS.get(record.status, 500)
    return HTTPException(code, {"status": record.status, "request_id": record.request_id})


@app.post("/ask")
def ask_post(body: AskRequest, background: BackgroundTasks):
    """Like GET /ask, but takes a system prompt, compression stages or a preset, and
    knowledge-base chunks, and returns the request_id of the row saved for it (also
    on failure, in `detail`). `over_limit` says whether the reply went over soft_output_limit."""
    record = db.RequestRecord(endpoint="/ask", model=MODEL)
    try:
        text = _answer(
            record, pipeline.Prompt(body.prompt, body.system), body.selected_stages(), body.cache,
            body.soft_output_limit, body.selected_kb_strategy(), background=background,
        )
    except Exception:
        raise _request_error(record) from None
    if record.status == db.STATUS_NOT_COMPLETED:
        # Gemini stopped before the end or listed errors: whatever text came back
        # is partial, so it's a failed request, not an answer (it's never cached either)
        raise _request_error(record)
    return {
        "text": text,
        "request_id": record.request_id,
        "cache_status": record.cache_status,
        "cache_hit": record.cache_hit,  # which cache answered: "exact", "semantic", or None
        "kb_strategy": record.kb_strategy,  # chunking strategy the KB chunks came from, or None
        "over_limit": bool(record.over_limit),
    }


def _answer(
    record: db.RequestRecord,
    prompt: pipeline.Prompt,
    stages=(),
    cache="off",
    soft_output_limit: int | None = DEFAULT_SOFT_OUTPUT_LIMIT,
    kb_strategy: str | None = None,
    background: BackgroundTasks | None = None,
) -> str:
    """Add knowledge-base chunks, compress the prompt, send it to Gemini and return the reply text.

    `soft_output_limit` is the reply length Gemini is asked to aim for (None for
    no limit), see _call_gemini. `kb_strategy` picks the chunks put before the
    prompt (None for none). Fills `record` along the way and saves it at the
    end, also when something raises (the error is re-raised after that).
    The answer is stored in the semantic cache by `background`, after the
    reply is sent, or before returning when there is none.
    """
    start = time.perf_counter()
    record.compression = pipeline.label(stages)
    record.compression_version = pipeline.PIPELINE_VERSION
    # Decided before anything can fail: "disabled" means the server's caches are off
    use_cache = cache != "off" and (response_cache.enabled or SEMANTIC_CACHE_ENABLED)
    if use_cache:
        record.cache_status = "refresh" if cache == "refresh" else "miss"
    else:
        record.cache_status = "off" if cache == "off" else "disabled"
    record.soft_output_limit = soft_output_limit
    record.kb_strategy = kb_strategy
    try:
        if kb_strategy is not None:
            # Before the cache lookups, since both caches key on the chunks
            kb_start = time.perf_counter()
            try:
                prompt = replace(prompt, context=_kb_context(prompt.text, kb_strategy))
            finally:
                record.latency_kb_ms = _ms_since(kb_start)

        key = make_cache_key(
            model=MODEL, prompt=prompt.text, system=prompt.system,
            context=tuple((chunk.text, chunk.source) for chunk in prompt.context),
            compression=record.compression, pipeline_version=pipeline.fingerprint(stages),
            soft_output_limit=soft_output_limit,
        )
        record.prompt_hash = key
        # Anything besides the prompt that changes the answer, so the semantic
        # cache only reuses answers made with the same stages and output limit.
        cache_settings = f"{pipeline.fingerprint(stages)}\0{soft_output_limit}"
        if use_cache:
            cached = response_cache.get(key) if cache == "use" else None
            if cached is not None:
                _mark_cache_hit(record, "exact")
                record.input_tokens_raw = cached.input_tokens_raw
                record.input_tokens_compressed = cached.input_tokens_compressed
                return cached.text
            # Exact miss: try an earlier prompt that means the same
            if cache == "use" and SEMANTIC_CACHE_ENABLED:
                cache_start = time.perf_counter()
                similar = _cache_lookup(prompt, cache_settings)
                record.latency_cache_ms = _ms_since(cache_start)
                if similar is not None:
                    _mark_cache_hit(record, "semantic")
                    return similar

        compress_start = time.perf_counter()
        try:
            compressor_service = CompressorService(prompt, model_package, stages=stages)
        finally:
            record.latency_compress_ms = _ms_since(compress_start)

        count_start = time.perf_counter()
        try:
            token_info = compressor_service.get_token_information()
            # Each count fits the db, but a prompt's adds up its text's and its system prompt's
            if max(token_info["uncompressed_input_tokens"], token_info["compressed_input_tokens"]) > MAX_TOKEN_COUNT:
                raise UnreadableReply("the token counts add up to more than the db holds", status_code=200)
            record.input_tokens_raw = token_info["uncompressed_input_tokens"]
            record.input_tokens_compressed = token_info["compressed_input_tokens"]
        finally:
            record.latency_count_ms = _ms_since(count_start)

        original_prompt = prompt  # the semantic cache works on the prompt before compression
        prompt = compressor_service.compressed_prompt
        logger.info("Request %s sent to %s (compression=%s)", record.request_id, MODEL, record.compression)
        upstream_start = time.perf_counter()
        try:
            text = _call_gemini(record, prompt, soft_output_limit)
        finally:
            record.latency_upstream_ms = _ms_since(upstream_start)
        logger.log(
            logging.WARNING if record.over_limit else logging.INFO,
            "Reply %s: %s output + %s thought tokens, soft limit %s%s",
            record.request_id,
            record.output_tokens,
            record.thought_tokens,
            soft_output_limit,
            f" (OVER by {record.over_limit_by})" if record.over_limit else "",
        )
        if use_cache and record.status == db.STATUS_OK and text.strip():
            response_cache.put(key, CachedResponse(
                text=text, input_tokens_raw=record.input_tokens_raw,
                input_tokens_compressed=record.input_tokens_compressed,
                output_tokens=record.output_tokens,
            ))
            if SEMANTIC_CACHE_ENABLED:
                if background is None:
                    _cache_store(original_prompt, cache_settings, text)
                else:  # embedding the question and writing to Redis shouldn't hold up the reply
                    background.add_task(_cache_store, original_prompt, cache_settings, text)
        return text
    except Exception as exc:
        fill_from_error(record, exc)  # sets status + error fields, then the error still goes out
        raise
    finally:
        # Free-form provider/exception messages can echo prompts and answers,
        # even when truncated. Persist status, HTTP code and error type only.
        record.error_message = None
        record.latency_total_ms = _ms_since(start)
        _save(record)


def _kb_context(question, strategy):
    """The KB_TOP_K knowledge-base chunks closest to the question, labelled with their ids."""
    try:
        hits = retrieve(question, k=KB_TOP_K, strategy=strategy)
    except FileNotFoundError:
        logger.error("No %s knowledge-base index, build it with: uv run python -m kb.embed --strategy %s",
                     strategy, strategy)
        raise
    return tuple(pipeline.Chunk(hit["text"], hit["id"]) for hit in hits)


def _mark_cache_hit(record, kind):
    """Fill `record` for an answer that came from the `kind` cache ("exact" or "semantic")."""
    record.cache_status = "hit"
    record.cache_hit = kind
    record.status = db.STATUS_OK
    # These fields measure newly consumed upstream usage, not the
    # original generation replayed from memory.
    for column in ("input_tokens_reported", "output_tokens", "thought_tokens", "cached_tokens", "total_tokens"):
        setattr(record, column, 0)
    record.cost_usd = 0.0
    record.latency_compress_ms = record.latency_count_ms = record.latency_upstream_ms = 0.0


def _cache_lookup(prompt, settings):
    """The semantic cache's answer, or None. A cache problem (e.g. Redis not
    running) is logged and counts as a miss, so the request still goes to Gemini."""
    try:
        return semantic.lookup(prompt, MODEL, settings)
    except Exception as exc:
        # Only the error type: messages can include request data
        logger.error("Semantic cache lookup failed (%s)", type(exc).__name__)
        return None


def _cache_store(prompt, settings, text):
    """Save the answer in the semantic cache. A cache problem is logged, never shown to the user."""
    try:
        semantic.store(prompt, MODEL, settings, text)
    except Exception as exc:
        logger.error("Could not save the answer to the semantic cache (%s)", type(exc).__name__)


def _call_gemini(record, prompt, soft_output_limit):
    """Send the prompt, asking Gemini to keep the reply under soft_output_limit
    tokens, and return the reply text.

    There's no hard cap, so a reply is never cut off (cut-off JSON or code would
    be broken). One that goes over anyway is sent back whole and flagged in the
    record: over_limit = 1 and over_limit_by = how many output tokens over.
    """
    system = prompt.system
    if soft_output_limit is not None:
        hint = length_hint(soft_output_limit)
        system = f"{system}\n\n{hint}" if system else hint
    kwargs = {"model": MODEL, "input": prompt.render()}
    if system is not None:
        kwargs["system_instruction"] = system

    interaction = client.interactions.create(**kwargs)
    fill_from_interaction(record, interaction)  # tokens, status, ids (gemini_parse.py)
    if soft_output_limit is not None and record.output_tokens is not None:
        record.over_limit_by = max(record.output_tokens - soft_output_limit, 0)
        record.over_limit = int(record.over_limit_by > 0)
    return reply_text(interaction)


def length_hint(soft_output_limit):
    """The line added to the system prompt that asks for a reply under the limit."""
    words = soft_output_limit * 3 // 4  # roughly 0.75 English words per token
    return (
        f"Aim to keep your answer under {soft_output_limit} tokens (about {words} words). "
        "This is a guideline, not a hard limit: always finish your answer, and never "
        "cut code, JSON or other structured output short to stay under it."
    )


def _save(record):
    """Write the request's row. A db problem is logged, never shown to the user."""
    try:
        if record.status is None:  # shouldn't happen, but insert_request needs one
            record.status = db.STATUS_INTERNAL_ERROR
        db.insert_request(record)
    except Exception:
        # Exception messages can include request data. Keep logs metadata-only.
        logger.error("Could not save request %s to the db", record.request_id)


@app.get("/telemetry/summary")
def telemetry_summary(
    model: str | None = None,
    # must be one of db.STATUSES, anything else gets a 422
    status: Annotated[str | None, Query(pattern=f"^({'|'.join(db.STATUSES)})$")] = None,
    # ISO 8601, which db.py reads the same way as `python db.py summary` does. Taken
    # as a datetime, a basic-format date like 20261008 would be seconds since 1970.
    since: str | None = None,  # inclusive, UTC if no offset
    until: str | None = None,  # not inclusive
):
    """Counts per status, tokens, cost and latency for the stored requests."""
    try:
        return db.summarize_requests(model=model, status=status, since=since, until=until)
    except ValueError as exc:  # since/until isn't ISO 8601, or can't be in UTC (e.g. 0001-01-01T00:00+01:00)
        raise HTTPException(422, str(exc)) from exc


# ------------------------------------------------------------ knowledge hub API
# Used by the Knowledge Hub tab in ui.py. Added pages are saved to
# kb/user_corpus/ and the index is rebuilt in the background (see kb/manage.py),
# so /ask with kb=true uses them without a restart.


class KbPage(BaseModel):
    name: UnicodeText
    text: UnicodeText  # saved as UTF-8, which half a surrogate pair can't be written as


@app.get("/kb/pages")
def kb_pages():
    """Every page (base pages are read-only) and the index status."""
    return {"pages": kb_manage.list_pages(), "status": kb_manage.status()}


@app.post("/kb/pages", status_code=201)
def kb_add_page(page: KbPage, background: BackgroundTasks):
    """Add (or replace) a user page and rebuild the index in the background."""
    try:
        saved = kb_manage.add_page(page.name, page.text)
    except kb_manage.PageError as exc:
        raise HTTPException(400, str(exc)) from None
    _schedule_rebuild(background)
    logger.info("Knowledge-base page %s %s", saved["name"], "replaced" if saved["replaced"] else "added")
    return {**saved, "status": "rebuilding"}


@app.delete("/kb/pages/{name}")
def kb_delete_page(name: str, background: BackgroundTasks):
    """Remove a user page and rebuild the index in the background."""
    try:
        removed = kb_manage.delete_page(name)
    except kb_manage.PageError as exc:
        raise HTTPException(400, str(exc)) from None
    except FileNotFoundError:
        raise HTTPException(404, f"no user page called {name!r}") from None
    _schedule_rebuild(background)
    logger.info("Knowledge-base page %s removed", removed)
    return {"name": removed, "status": "rebuilding"}


@app.post("/kb/rebuild", status_code=202)
def kb_rebuild(background: BackgroundTasks):
    """Rebuild the index without changing pages, e.g. if there's none yet."""
    _schedule_rebuild(background)
    return {"status": "rebuilding"}


@app.get("/kb/status")
def kb_status():
    return kb_manage.status()


@app.get("/kb/search")
def kb_search(q: str, k: Annotated[int, Query(ge=1, le=10)] = KB_TOP_K):
    """The chunks /ask with kb=true would add for this question, without calling Gemini."""
    try:
        return {"hits": retrieve(q, k=k, strategy=DEFAULT_KB_STRATEGY)}
    except FileNotFoundError:
        raise HTTPException(409, "no knowledge-base index yet, rebuild it first") from None


def _schedule_rebuild(background):
    kb_manage.mark_pending()
    background.add_task(kb_manage.rebuild)


@app.get("/cache")
def list_cache():
    return {
        "enabled": response_cache.enabled,
        "ttl_seconds": response_cache.ttl_seconds,
        "max_entries": response_cache.max_entries,
        "entries": [
            {
                "key": key,
                "text": r.text,
                "input_tokens_raw": r.input_tokens_raw,
                "input_tokens_compressed": r.input_tokens_compressed,
                "output_tokens": r.output_tokens,
                "expires_in_seconds": round(left, 1),
            }
            for key, r, left in response_cache.entries()
        ],
        "semantic": {"enabled": SEMANTIC_CACHE_ENABLED},
    }


@app.delete("/cache/key/{key}")
def delete_cache_key(key: str):
    return {"deleted": response_cache.delete(key)}


@app.delete("/cache")
def clear_cache():
    response_cache.clear()
    return {"cleared": True}

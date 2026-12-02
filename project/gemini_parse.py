"""Copy what Gemini tells us into a RequestRecord (see db.py).

fill_from_interaction: for a reply that came back.
fill_from_error: for a call that raised.
reply_text: the answer to send back to the user.
UnreadableReply: raised for a reply that couldn't be read.

Neither fill_ touches the database. main.py calls one of them, then saves the record.
Field names are from a real gemini-3.5-flash reply: interaction.status / id /
errors, and interaction.usage.total_input_tokens / total_output_tokens /
total_thought_tokens / total_cached_tokens / total_tokens. Any of them can be
missing, so everything is read with _get and left None if it isn't there. A
token count is left None too if it isn't an int from 0 to MAX_TOKEN_COUNT.
record.model stays the model the request was sent to (main.MODEL). The reply's
interaction.model can name another, e.g. the version behind it, and a cache hit
or a failure only has the first, so all of a model's new rows are under one name
(rows saved by earlier versions keep the name their reply gave).
When a reply doesn't match the SDK's schema (e.g. it has no status, or a token
count isn't a number), create() hands back a plain dict instead, which _get
reads too.
Every lone surrogate (half of a surrogate pair, e.g. a JSON "\\udce9" escape) in
text taken from a reply or an error becomes U+FFFD, the replacement character:
sqlite3 can't save one, and an answer with one can't be sent as UTF-8 (a 500).
"""

import re

import httpx
from google.genai import errors as genai_errors

import db

MAX_ERROR_MESSAGE = 300  # keep error text short, and it shouldn't carry the prompt
# The most the db's INTEGER columns hold. A bigger number can't be saved, and the
# request would be answered without its row. No real token count comes near it.
MAX_TOKEN_COUNT = 2**63 - 1
# JSON can escape half of a surrogate pair on its own. The SDK's schema check
# refuses such a reply, and then it reads it with json.loads, which keeps it.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


class UnreadableReply(Exception):
    """Gemini answered with something that couldn't be read, e.g. a page from a
    proxy in between. fill_from_error saves it as an upstream_error, like the
    SDK's own error for such a reply to interactions.create, with status_code
    as its HTTP code (None when it isn't known)."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def _valid_unicode(text):
    return _LONE_SURROGATE.sub("\ufffd", text)


def _short(text):
    text = " ".join(_valid_unicode(str(text)).split())
    return text[:MAX_ERROR_MESSAGE] if text else None


def _join(*parts):
    return ": ".join(str(part) for part in parts if part)


def _get(obj, name):
    """obj.name, or obj[name] for a dict. None if it's missing."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _int_or_none(value):
    # a dict reply can have anything here, and the summary adds these up. Even a
    # typed reply can have any int, and one the db can't save would lose the row
    is_int = isinstance(value, int) and not isinstance(value, bool)
    return value if is_int and 0 <= value <= MAX_TOKEN_COUNT else None


def reply_text(interaction):
    text = _get(interaction, "output_text")
    # a dict reply has no output_text if there's no text
    return _valid_unicode(text) if isinstance(text, str) else ""


def fill_from_interaction(record, interaction):
    """Fill the record from a reply that came back from interactions.create."""
    usage = _get(interaction, "usage")

    interaction_id = _get(interaction, "id")
    # a dict reply can have anything here too, and a list or dict id couldn't be saved at all
    record.interaction_id = (
        _valid_unicode(interaction_id) if isinstance(interaction_id, str) and interaction_id else None
    )
    record.input_tokens_reported = _int_or_none(_get(usage, "total_input_tokens"))
    record.output_tokens = _int_or_none(_get(usage, "total_output_tokens"))
    record.thought_tokens = _int_or_none(_get(usage, "total_thought_tokens"))
    record.cached_tokens = _int_or_none(_get(usage, "total_cached_tokens"))
    record.total_tokens = _int_or_none(_get(usage, "total_tokens"))

    gemini_status = _get(interaction, "status")
    errors = _get(interaction, "errors") or []
    if not isinstance(errors, list):
        errors = [errors]
    if gemini_status == "completed" and not errors:
        record.status = db.STATUS_OK
    else:
        # came back, but not "completed" (or it listed errors)
        record.status = db.STATUS_NOT_COMPLETED
        record.error_type = _valid_unicode(str(gemini_status)) if gemini_status else None
        record.error_message = _short(
            "; ".join(_join(_get(e, "code"), _get(e, "message")) or str(e) for e in errors)
        )


def fill_from_error(record, exc):
    """Fill the record from an exception raised while calling Gemini."""
    record.error_type = type(exc).__name__
    record.error_message = _short(getattr(exc, "message", None) or exc)

    # interactions.create turns httpx's errors into its own (APITimeoutError is a
    # kind of APIConnectionError, so it's checked first). models.count_tokens lets
    # httpx's out, including two that aren't a TransportError: DecodingError for
    # a body that can't be decompressed, and TooManyRedirects
    names = {cls.__name__ for cls in type(exc).__mro__}
    status_code = getattr(exc, "status_code", None)
    if status_code is None and isinstance(exc, genai_errors.APIError):
        status_code = exc.code  # models.count_tokens raises these, with the code in .code
    if isinstance(exc, httpx.TimeoutException) or "APITimeoutError" in names:
        record.status = db.STATUS_TIMEOUT
    elif isinstance(exc, httpx.RequestError) or (
        names & {"APIConnectionError", "NoResponseError"}
    ):
        record.status = db.STATUS_CONNECTION_ERROR
    elif isinstance(status_code, int) or isinstance(exc, UnreadableReply):
        # the SDK's HTTP errors (4xx / 5xx, including 429), or a reply it couldn't
        # read (UnreadableReply for a token count: a 200, or no code when the
        # error reading it doesn't say what the code was)
        record.status = db.STATUS_UPSTREAM_ERROR
        record.http_status = status_code
        # its message has the whole response body in it, which for a 2xx is the
        # answer itself, so only keep Gemini's own error ({"error": {...}}) if there is one.
        # Some errors (e.g. 402 out of prepaid credits) come wrapped in a list: [{"error": {...}}]
        body = getattr(exc, "body", getattr(exc, "details", None))
        if isinstance(body, list) and body:
            body = body[0]
        error = _get(body, "error")
        record.error_message = _short(_join(_get(error, "status"), _get(error, "message")))
    else:
        record.status = db.STATUS_INTERNAL_ERROR

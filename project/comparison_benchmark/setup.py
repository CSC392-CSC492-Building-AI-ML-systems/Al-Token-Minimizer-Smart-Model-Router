"""Set up the comparison benchmark's KB index and Gemini clients."""

from pathlib import Path

FREE_GEMINI_MODEL = "gemini-3.5-flash-lite"
# The benchmark's own index, so the server's (which has the pages users added) isn't used or rebuilt
INDEX_DIR = Path(__file__).parent / "results" / "index"
# The GEMINI_TIMEOUT_SECONDS main.py accepts: its MIN_TIMEOUT_SECONDS and
# MAX_TIMEOUT_SECONDS (main can't be imported before setup_gemini)
MIN_TIMEOUT_SECONDS = 10
MAX_TIMEOUT_SECONDS = 86_400


def setup_kb(strategy=None):
    """Build the benchmark's KB index if it is missing or out of date, then return
    it as (metadata, vectors), for kb.retrieve.retrieve(index=...).

    It's made from the Markdown files in kb/corpus only, not the pages added
    through /kb, so every machine retrieves the same passages.
    Call once before benchmark retrieval.
    """
    from kb import embed, load
    from kb.chunk import CHUNKERS, DEFAULT_STRATEGY
    from kb.retrieve import load_index

    strategy = DEFAULT_STRATEGY if strategy is None else strategy
    if strategy not in CHUNKERS:
        raise ValueError(f"unknown KB strategy {strategy!r}; expected one of {sorted(CHUNKERS)}")

    version = load.kb_version(load.load_corpus(load.CORPUS_DIR))
    try:
        metadata, vectors = load_index(strategy, INDEX_DIR)
        if metadata.get("kb_version") == version:
            return metadata, vectors
    except FileNotFoundError:
        pass
    return embed.build_index(strategy, INDEX_DIR, load.CORPUS_DIR)


def _timeout_seconds():
    """GEMINI_TIMEOUT_SECONDS, checked as main.py checks it (main can't be imported
    before setup_gemini). Without a timeout a direct call on a dead connection, e.g.
    after the computer slept, would wait forever."""
    import os

    seconds = float(os.environ.get("GEMINI_TIMEOUT_SECONDS", "120"))
    if not MIN_TIMEOUT_SECONDS <= seconds <= MAX_TIMEOUT_SECONDS:  # (turns away NaN too)
        raise ValueError(f"GEMINI_TIMEOUT_SECONDS must be from {MIN_TIMEOUT_SECONDS} to {MAX_TIMEOUT_SECONDS} "
                         "seconds (Gemini refuses a shorter deadline)")
    return seconds


def setup_gemini():
    """Prepare a direct Gemini client and configure the proxy model for this process.

    Call before importing ``main``. The app reads ``GEMINI_MODEL`` during
    import, so both direct and proxy calls use the same model. Direct calls
    time out after GEMINI_TIMEOUT_SECONDS and aren't tried again by the SDK,
    as the proxy's aren't.
    """
    import os
    import sys

    from dotenv import load_dotenv
    from google import genai

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set; add it to project/.env")
    timeout_seconds = _timeout_seconds()

    loaded_main = sys.modules.get("main")
    if loaded_main is not None and (
        loaded_main.MODEL != FREE_GEMINI_MODEL
        or loaded_main.model_package.tokenizer.model != FREE_GEMINI_MODEL
    ):
        raise RuntimeError(
            "Call setup_gemini() before importing main so both benchmark paths use one model"
        )

    os.environ["GEMINI_MODEL"] = FREE_GEMINI_MODEL
    client = genai.Client(
        api_key=api_key,
        http_options=genai.types.HttpOptions(
            timeout=int(timeout_seconds * 1000),  # the SDK takes ms
            # No retries in the SDK, the same options as main.client's (see main.py for
            # why they look like this). run.py tries a call again itself, after
            # RETRY_WAITS, and the SDK's own retries would make each try up to 4 calls.
            retry_options=genai.types.HttpRetryOptions(attempts=1, http_status_codes=[0]),
        ),
    )
    return client, FREE_GEMINI_MODEL

"""Set up the comparison benchmark's KB index and Gemini clients."""

from pathlib import Path

FREE_GEMINI_MODEL = "gemini-3.5-flash-lite"
# The benchmark's own index, so the server's (which has the pages users added) isn't used or rebuilt
INDEX_DIR = Path(__file__).parent / "results" / "index"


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


def setup_gemini():
    """Prepare a direct Gemini client and configure the proxy model for this process.

    Call before importing ``main``. The app reads ``GEMINI_MODEL`` during
    import, so both direct and proxy calls use the same model.
    """
    import os
    import sys

    from dotenv import load_dotenv
    from google import genai

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set; add it to project/.env")

    loaded_main = sys.modules.get("main")
    if loaded_main is not None and (
        loaded_main.MODEL != FREE_GEMINI_MODEL
        or loaded_main.model_package.tokenizer.model != FREE_GEMINI_MODEL
    ):
        raise RuntimeError(
            "Call setup_gemini() before importing main so both benchmark paths use one model"
        )

    os.environ["GEMINI_MODEL"] = FREE_GEMINI_MODEL
    return genai.Client(api_key=api_key), FREE_GEMINI_MODEL

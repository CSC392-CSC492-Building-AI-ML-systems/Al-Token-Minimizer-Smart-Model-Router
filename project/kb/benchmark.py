"""Compare sending no docs, the retrieved chunks, or all the docs with a question.

Each test question goes to Gemini once per mode, through the same code as
POST /ask with caching and compression off:

    none    just the question, like /ask without kb
    chunks  the top KB_TOP_K chunks of the default strategy, like /ask with kb=true
    whole   every page of the doc set, then the question

and the report compares the tokens Gemini reports and how many answers have the
expected answer in them, over the questions answered in every mode. The answer
check only looks for a keyword, so it catches an answer that misses the point,
not a subtly wrong one.

There are two doc sets:

    fastapi  the FastAPI tutorial in kb/corpus/, questions from kb.evaluate.
             Gemini already knows FastAPI, so this shows what the KB adds
             to a topic the model has seen.
    zorbit   docs for a made-up product in kb/zorbit/, so Gemini can only
             answer from what it's given.

Each doc set gets its own index in kb/results/index/, built the first time
and again whenever its pages change, so the KB that /ask uses isn't touched.

This makes real Gemini calls (one per question per mode) and uses your API
quota. The whole-docs requests are large, so a free-tier key may get rate
limited; the script waits and retries, as it does when Gemini is overloaded
(5xx). Run from the project folder:
    uv run python -m kb.benchmark                          # fastapi, every mode
    uv run python -m kb.benchmark --docs zorbit
    uv run python -m kb.benchmark --modes none chunks      # only some modes
    uv run python -m kb.benchmark --limit 3                # first 3 questions, to try it out

Results (a telemetry db, every answer and the report) go to kb/results/<time>-<docs>/.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from kb import evaluate
from kb.chunk import DEFAULT_STRATEGY
from kb.load import CORPUS_DIR, kb_version, load_corpus
from kb.zorbit import cases as zorbit_cases

RESULTS_DIR = Path(__file__).parent / "results"
MODES = ("none", "chunks", "whole")
SYSTEM = "Answer the question using the documentation in the context."
# The longest wait between calls or before a retry: a day, as long as a daily quota takes to come back,
# and far below what time.sleep can do. Its limit depends on the platform; on Linux even
# threading.TIMEOUT_MAX overflows, as time.sleep adds it to the monotonic clock in nanoseconds.
MAX_WAIT = 24 * 60 * 60
# Gemini's answers worth waiting for and asking again: rate limited, overloaded ("high demand")
# or out of time (504 DEADLINE_EXCEEDED), as benchmark/run.py and comparison_benchmark have it
RETRY_HTTP = {429, 500, 502, 503, 504}

# Question -> keywords, any one of which a correct answer should contain (case doesn't matter)
ANSWERS = {
    "How do I make a query parameter optional?": ("none",),
    "How can I force the client to send a certain query parameter?": ("default",),
    "Will a bool query param accept values like yes or on?": ("true",),
    "How do I limit a path parameter to a fixed list of allowed values?": ("enum",),
    "Can a path parameter hold a file path that has slashes in it?": (":path",),
    "My /users/me route gets caught by /users/{user_id}, how do I fix it?": ("order", "before"),
    "What happens if someone passes text where my path param expects an int?": ("422", "validation"),
    "How do I accept JSON data in a POST endpoint?": ("basemodel",),
    "How do I turn the request body model into a dict?": ("model_dump", ".dict("),
    "How does FastAPI tell body, path and query parameters apart?": ("pydantic",),
    "My React app on another port can't call my API, what do I set up?": ("corsmiddleware",),
    "Can I allow all origins with * and still send cookies?": ("allow_credentials",),
    "What is the OPTIONS request a browser sends before the real one?": ("preflight",),
    "How do I reuse the same query parameters across several endpoints?": ("depends",),
    "How can I stop repeating the same Annotated Depends type everywhere?": ("annotated[",),
    "Should my dependency be async def or a normal def?": ("either", "both", "doesn't matter", "does not matter"),
    "How do I send an email after the response has been returned?": ("backgroundtasks",),
    "What should I use for heavy work that runs outside the web process?": ("celery",),
    "How do I write tests for my endpoints?": ("testclient",),
    "Where should the test file go relative to my app?": ("test_",),
    "How do I keep the password out of what my endpoint returns?": ("response_model", "userout", "output model"),
    "How do I leave out fields that were never set from the response?": ("exclude_unset",),
    "How do I turn off the response model for one endpoint?": ("response_model=none", "response_model = none"),
    "What command starts the development server?": ("fastapi dev", "uvicorn"),
    "Where do I find the interactive API documentation?": ("/docs",),
    "Where is the OpenAPI schema for my app?": ("openapi.json",),
    "How do I install FastAPI?": ("fastapi[standard]", "pip install fastapi", "uv add fastapi"),
}

# Doc set -> (page folder, [(question, keywords)])
DOC_SETS = {
    "fastapi": (CORPUS_DIR, [(question, ANSWERS[question]) for question, _, _ in evaluate.CASES]),
    "zorbit": (Path(zorbit_cases.__file__).parent / "corpus", zorbit_cases.CASES),
}


def is_correct(keywords, answer):
    return any(keyword in answer.lower() for keyword in keywords)


def check_cases(docs):
    """Fail if a question's keywords are all missing from its doc set, so a typo can't count as a wrong answer."""
    folder, cases = DOC_SETS[docs]
    text = "\n".join(page.text for page in load_corpus(folder)).lower()
    for question, keywords in cases:
        if not any(keyword in text for keyword in keywords):
            raise ValueError(f"none of {keywords} is in the {docs} docs (question: {question!r})")


def get_index(docs, strategy=DEFAULT_STRATEGY):
    """The doc set's own index, built if it's missing or its pages changed."""
    from kb.embed import build_index
    from kb.retrieve import load_index

    folder, _ = DOC_SETS[docs]
    index_dir = RESULTS_DIR / "index" / docs
    try:
        meta, vectors = load_index(strategy, index_dir)
        if meta["kb_version"] == kb_version(load_corpus(folder)):
            return meta, vectors
    except FileNotFoundError:
        pass
    print(f"building the {strategy} index for {docs}...")
    return build_index(strategy, index_dir, folder)


def ask(main, question, mode, whole, index, retries, backoff):
    """Send one question the way POST /ask would and return (answer, record, retrieval ms).
    Waits and tries again when Gemini answers with one of RETRY_HTTP, each wait twice the one
    before up to MAX_WAIT; any other error (a timeout, say) is returned as the record's status."""
    from compressor.pipeline import Chunk, Prompt
    from kb.retrieve import retrieve
    import db

    retrieval_ms = 0.0
    context = ()
    if mode == "whole":
        context = whole
    elif mode == "chunks":
        start = time.perf_counter()
        hits = retrieve(question, k=main.KB_TOP_K, index=index)
        retrieval_ms = (time.perf_counter() - start) * 1000
        context = tuple(Chunk(hit["text"], hit["id"]) for hit in hits)

    # No system prompt without docs, like /ask without kb: asking Gemini to use
    # documentation that isn't there makes it refuse instead of answering
    prompt = Prompt(question, SYSTEM if context else None, context)
    wait = backoff
    for attempt in range(retries + 1):
        record = db.RequestRecord(endpoint=f"kb.benchmark/{mode}", model=main.MODEL)
        try:
            return main._answer(record, prompt, (), "off", None), record, retrieval_ms
        except Exception:
            if record.http_status not in RETRY_HTTP or attempt == retries:
                return "", record, retrieval_ms
            print(f"    HTTP {record.http_status}, waiting {wait:.0f}s")
            time.sleep(wait)
            # one doubling at a time: backoff * 2**attempt can pass MAX_WAIT, and from a
            # backoff of 0 it raises OverflowError (int too large) after 1024 retries
            wait = min(wait * 2, MAX_WAIT)


def summarize(results, modes=MODES):
    """Each mode's requests and failures, and its averages and correct answers over the questions
    answered in every mode: a question that failed in one mode would otherwise count in the other
    modes only. A mode that answered none has no averages, and leaves the others their questions."""
    answered = [{r["question"] for r in results if r["mode"] == mode and r["status"] == "ok"} for mode in modes]
    compared = set.intersection(*[questions for questions in answered if questions] or [set()])
    summary = {}
    for mode in modes:
        rows = [r for r in results if r["mode"] == mode]
        ok = [r for r in rows if r["status"] == "ok" and r["question"] in compared]

        def average(column):
            values = [r[column] for r in ok if r[column] is not None]
            return sum(values) / len(values) if values else None

        summary[mode] = {
            "requests": len(rows),
            "failed": sum(r["status"] != "ok" for r in rows),
            "compared": len(ok),
            "correct": sum(r["correct"] for r in ok),
            "input_tokens": average("input_tokens"),
            "output_tokens": average("output_tokens"),
            "thought_tokens": average("thought_tokens"),
            "total_tokens": average("total_tokens"),
            "latency_ms": average("latency_ms"),
        }
    return summary


def report(summary, results):
    modes = list(summary)
    lines = [f"{'average':<16}" + "".join(f"{mode:>10}" for mode in modes)]
    for column in ("input_tokens", "output_tokens", "thought_tokens", "total_tokens", "latency_ms"):
        values = (summary[mode][column] for mode in modes)
        # None: no question to compare (0 would look like the cheapest mode), or Gemini didn't report it
        lines.append(f"{column:<16}" + "".join("-".rjust(10) if value is None else f"{value:>10.0f}" for value in values))
    lines.append(f"{'correct':<16}" + "".join(
        f"{summary[mode]['correct']:>7}/{summary[mode]['compared']:<2}" for mode in modes
    ))
    failed = {mode: summary[mode]["failed"] for mode in modes if summary[mode]["failed"]}
    if failed:
        compared = max(summary[mode]["compared"] for mode in modes)  # the same in every mode that answered any
        silent = [mode for mode in modes if summary[mode]["failed"] == summary[mode]["requests"]]
        # quoted, since one mode is called none
        but = f" but {', '.join(map(repr, silent))}, which answered no questions" if 0 < len(silent) < len(modes) else ""
        questions = len({r["question"] for r in results})
        lines.append(f"over the {compared} of {questions} questions answered in every mode{but}")
        lines.append(f"failed requests: {failed}")
        lines += [f"  {r['mode']:<6} {r['status']:<16} {r['question']}" for r in results if r["status"] != "ok"]
    return "\n".join(lines)


def run(docs="fastapi", modes=MODES, limit=None, delay=5.0, retries=4, backoff=20.0):
    # before anything is called: a limit of 0 would run every question, -1 all but the last,
    # retries -1 ask nothing and crash, and a wait time.sleep can't do (negative or inf, say) fail
    # after a paid call, with none of the answers saved
    if limit is not None and limit < 1:
        sys.exit("limit must be positive")
    if retries < 0 or not 0 <= delay <= MAX_WAIT or not 0 <= backoff <= MAX_WAIT:  # (turns away NaN too)
        sys.exit(f"retries must be nonnegative, and delay and backoff from 0 to {MAX_WAIT} seconds")
    check_cases(docs)
    out = RESULTS_DIR / f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{docs}"
    out.mkdir(parents=True)
    # main reads these when it's imported: its own db for this run, and no semantic cache
    os.environ["TELEMETRY_DB_PATH"] = str(out / "telemetry.db")
    os.environ["SEMANTIC_CACHE_ENABLED"] = "false"
    import db
    import main
    from compressor.pipeline import Chunk
    from kb.retrieve import retrieve

    db.init_db()  # in case main was imported earlier, with another db
    folder, cases = DOC_SETS[docs]
    whole = tuple(Chunk(page.text, page.name) for page in load_corpus(folder))
    index = None
    if "chunks" in modes:
        index = get_index(docs)
        retrieve("warm up", k=1, index=index)  # load the model before timing anything
    cases = cases[:limit] if limit is not None else cases
    print(f"{docs}: {len(cases)} questions x {len(modes)} modes ({', '.join(modes)}), {main.MODEL}, "
          f"{len(whole)} pages\n")

    results = []
    for number, (question, keywords) in enumerate(cases, start=1):
        for mode in modes:
            answer, record, retrieval_ms = ask(main, question, mode, whole, index, retries, backoff)
            results.append({
                "question": question,
                "mode": mode,
                "status": record.status,
                "correct": record.status == "ok" and is_correct(keywords, answer),
                "input_tokens": record.input_tokens_reported,
                "output_tokens": record.output_tokens,
                "thought_tokens": record.thought_tokens,
                "total_tokens": record.total_tokens,
                "latency_ms": (record.latency_total_ms or 0) + retrieval_ms,
                "answer": answer,
            })
            print(f"{number:2d} {mode:<6} {record.status:<14} {record.total_tokens or 0:>6} tokens  {question}")
            time.sleep(delay)

    summary = summarize(results, modes)
    text = report(summary, results)
    meta = {"docs": docs, "modes": list(modes), "model": main.MODEL, "questions": len(cases), "pages": len(whole)}
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({**meta, "summary": summary}, indent=2), encoding="utf-8")
    (out / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\n{text}\n\nsaved to {out}/")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare no docs, retrieved chunks and all docs on real Gemini calls.")
    parser.add_argument("--docs", choices=list(DOC_SETS), default="fastapi")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--delay", type=float, default=5.0, help="seconds between calls (default 5)")
    parser.add_argument("--retries", type=int, default=4, help="retries after a 429 or 5xx (default 4)")
    parser.add_argument("--backoff", type=float, default=20.0, help="first wait before a retry, doubles (default 20)")
    args = parser.parse_args()
    run(args.docs, [mode for mode in MODES if mode in args.modes], args.limit, args.delay, args.retries, args.backoff)

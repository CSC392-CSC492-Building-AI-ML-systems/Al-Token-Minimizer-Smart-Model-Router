"""KB vs paste: what a user saves by uploading pages to the knowledge base
instead of pasting them into every prompt, and what it costs in correctness.

For each scenario (1 or 2 uploaded pages, see cases.py) and each question
about those pages, two requests go through POST /ask:

    paste  the full pages pasted into the prompt, then the question
    kb     only the question; the proxy adds the top 3 chunks retrieved from
           a KB that holds only the scenario's pages (the KB ships empty)

Both use the same system prompt, no compression and no cache, so the only
difference is how the documentation gets into the prompt. Requests run in a
shuffled order, so both conditions see the same Gemini load.

Reported per scenario and condition: pass rate, mean input/output/thinking/
total tokens, mean latency, and for kb how often retrieval found the chunk
with the answer. A kb failure where paste passed is listed separately: those
are the answers retrieval cost.

Run from the project folder (uses the real Gemini API):
    uv run python -m kb_benchmark                     # both scenarios, 2 repeats
    uv run python -m kb_benchmark --repeats 1 --scenarios 1-page
Results go to kb_benchmark/results/<run>/ (gitignored): results.jsonl,
report.json and report.md.
"""

import json
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from kb_benchmark.cases import QUESTIONS, SCENARIOS

RESULTS_DIR = Path(__file__).parent / "results"
CONDITIONS = ("paste", "kb")
SYSTEM = "Answer the question in at most three sentences, using the supplied documentation."
TOKEN_FIELDS = ("input_tokens_reported", "output_tokens", "thought_tokens", "total_tokens")
RETRY_STATUSES = {429, 500, 502, 503, 504}


# ---------------------------------------------------------------- the KB


def make_index(pages, strategy, embed):
    """An in-memory index of only these pages: (chunk dicts, vectors).
    `embed` takes a list of texts and returns normalized vectors."""
    from kb.chunk import CHUNKERS, chunk_pages

    chunks = chunk_pages(pages, CHUNKERS[strategy]())
    vectors = embed([chunk.text for chunk in chunks])
    return [{"id": c.id, "page": c.page, "text": c.text} for c in chunks], vectors


def search(index, question, k, embed):
    """The k chunks closest to the question, best first (cosine similarity)."""
    chunks, vectors = index
    query = embed([question])[0]
    scores = [sum(a * b for a, b in zip(vector, query)) for vector in vectors]
    best = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:k]
    return [{**chunks[i], "score": float(scores[i])} for i in best]


def paste_prompt(pages, question):
    """The prompt a user would write without a KB: every page, then the question."""
    docs = "\n\n".join(f"--- {page.name} ---\n{page.text.strip()}" for page in pages)
    return f"Here is some documentation:\n\n{docs}\n\nQuestion: {question}"


def answer_passes(reply, answers):
    reply = reply.casefold()
    return any(answer.casefold() in reply for answer in answers)


# ---------------------------------------------------------------- requests


def _post(client, body, retries=3):
    """POST /ask, retrying rate limits and upstream errors with a backoff."""
    for attempt in range(retries + 1):
        response = client.post("/ask", json=body)
        if response.status_code == 200 or response.status_code not in RETRY_STATUSES or attempt == retries:
            return response
        time.sleep(5 * 2**attempt)


def run_one(client, main, job, pages, index, embed):
    """Send one request and return its result row."""
    question = job["question"]
    retrieved = None
    body = {"prompt": question["question"], "system": SYSTEM, "stages": [], "cache": "off"}
    if job["condition"] == "paste":
        body["prompt"] = paste_prompt(pages, question["question"])
    else:
        body["kb"] = True
        retrieved = search(index, question["question"], main.KB_TOP_K, embed)

    original = main.retrieve
    main.retrieve = lambda text, k, strategy: retrieved  # the scenario's KB, not the built-in one
    try:
        response = _post(client, body)
    finally:
        main.retrieve = original

    row = {
        "scenario": job["scenario"],
        "question": question["id"],
        "condition": job["condition"],
        "repeat": job["repeat"],
        "http_status": response.status_code,
    }
    if response.status_code != 200:
        return {**row, "ok": False, "passed": False}
    data = response.json()
    telemetry = main.db.fetch_requests(request_id=data["request_id"])[0]
    row.update({field: telemetry[field] for field in TOKEN_FIELDS})
    row.update(
        ok=True,
        latency_ms=telemetry["latency_total_ms"],
        prompt_tokens=telemetry["input_tokens_raw"],
        passed=answer_passes(data["text"], question["answer"]),
        reply=data["text"],
    )
    if retrieved is not None:
        row["retrieved"] = [hit["id"] for hit in retrieved]
        row["retrieval_hit"] = any(question["evidence"] in hit["text"] for hit in retrieved)
    return row


# ---------------------------------------------------------------- report


def _mean(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return sum(values) / len(values) if values else None


def summarize(rows):
    """Per scenario and condition: pass rate, mean tokens and latency; kb vs paste."""
    summary = {}
    for scenario in dict.fromkeys(row["scenario"] for row in rows):
        result = {}
        for condition in CONDITIONS:
            group = [r for r in rows if r["scenario"] == scenario and r["condition"] == condition]
            ok = [r for r in group if r["ok"]]
            stats = {
                "requests": len(group),
                "errors": len(group) - len(ok),
                "pass_rate": sum(r["passed"] for r in ok) / len(ok) if ok else None,
                "latency_ms": _mean(ok, "latency_ms"),
                **{field: _mean(ok, field) for field in TOKEN_FIELDS},
            }
            if condition == "kb":
                stats["retrieval_hit_rate"] = _mean(ok, "retrieval_hit")
            result[condition] = stats
        paste, kb = result["paste"], result["kb"]
        result["kb_vs_paste"] = {
            field: (kb[field] - paste[field]) / paste[field] if kb[field] is not None and paste[field] else None
            for field in (*TOKEN_FIELDS, "latency_ms")
        }
        by_key = {(r["question"], r["repeat"], r["condition"]): r for r in rows if r["scenario"] == scenario}
        result["kb_failed_where_paste_passed"] = sorted(
            {
                question
                for (question, repeat, condition), r in by_key.items()
                if condition == "kb" and r["ok"] and not r["passed"]
                and by_key.get((question, repeat, "paste"), {}).get("passed")
            }
        )
        summary[scenario] = result
    return summary


def _pct(value):
    return "-" if value is None else f"{value:+.0%}"


def _num(value):
    return "-" if value is None else f"{value:,.0f}"


def report_markdown(meta, summary, rows):
    lines = [
        f"# KB vs paste {meta['run_id']}",
        "",
        f"Model `{meta['model']}`, KB strategy `{meta['strategy']}`, top {meta['top_k']} chunks, "
        f"{meta['repeats']} repeat(s), no compression, no cache. Tokens and latency are means per request.",
        "",
        "| scenario | condition | requests | errors | pass | retrieval hit | input tok | output tok "
        "| thinking tok | total tok | latency ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scenario, result in summary.items():
        for condition in CONDITIONS:
            s = result[condition]
            passed = "-" if s["pass_rate"] is None else format(s["pass_rate"], ".0%")
            hit = s.get("retrieval_hit_rate")
            hit = "-" if hit is None else format(hit, ".0%")
            lines.append(
                f"| {scenario} | {condition} | {s['requests']} | {s['errors']} | "
                f"{passed} | {hit} | {_num(s['input_tokens_reported'])} | "
                f"{_num(s['output_tokens'])} | {_num(s['thought_tokens'])} | {_num(s['total_tokens'])} | "
                f"{_num(s['latency_ms'])} |"
            )
    lines += ["", "## kb vs paste", "", "| scenario | input tok | total tok | latency | kb failed where paste passed |",
              "|---|---:|---:|---:|---|"]
    for scenario, result in summary.items():
        change = result["kb_vs_paste"]
        lines.append(
            f"| {scenario} | {_pct(change['input_tokens_reported'])} | {_pct(change['total_tokens'])} | "
            f"{_pct(change['latency_ms'])} | {', '.join(result['kb_failed_where_paste_passed']) or 'none'} |"
        )
    lines += ["", "## Per question", "", "| scenario | question | condition | passed | retrieval hit | total tok |",
              "|---|---|---|---|---|---:|"]
    for r in sorted(rows, key=lambda r: (r["scenario"], r["question"], r["condition"], r["repeat"])):
        hit = r.get("retrieval_hit")
        lines.append(
            f"| {r['scenario']} | {r['question']} | {r['condition']} | {'yes' if r['passed'] else 'no'} | "
            f"{'-' if hit is None else ('yes' if hit else 'no')} | {_num(r.get('total_tokens'))} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- run


def jobs_for(scenarios, repeats, seed=0):
    """Every (scenario, question, condition, repeat), each repeat in its own shuffled order."""
    order = random.Random(seed)
    jobs = []
    for repeat in range(repeats):
        batch = [
            {"scenario": name, "question": question, "condition": condition, "repeat": repeat}
            for name in scenarios
            for question in QUESTIONS
            if question["page"] in SCENARIOS[name]
            for condition in CONDITIONS
        ]
        order.shuffle(batch)
        jobs += batch
    return jobs


def run(scenarios=tuple(SCENARIOS), repeats=2, strategy=None, embed=None, results_dir=RESULTS_DIR, seed=0):
    """Run the benchmark and write the results. Returns the run folder."""
    from dotenv import load_dotenv

    load_dotenv()
    from kb.chunk import DEFAULT_STRATEGY
    from kb.load import CORPUS_DIR, load_corpus

    strategy = strategy or DEFAULT_STRATEGY
    if embed is None:
        from kb.embed import get_model

        def embed(texts):
            return get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    all_pages = {page.name: page for page in load_corpus(CORPUS_DIR)}
    pages = {name: [all_pages[p] for p in SCENARIOS[name]] for name in scenarios}
    indexes = {name: make_index(pages[name], strategy, embed) for name in scenarios}

    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_%fZ")
    out = Path(results_dir) / run_id
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="kb-benchmark-") as temp:
        previous_db = os.environ.get("TELEMETRY_DB_PATH")
        os.environ["TELEMETRY_DB_PATH"] = str(Path(temp) / "telemetry.db")
        try:
            import main
            from fastapi.testclient import TestClient

            main.db.init_db()
            meta = {
                "run_id": run_id,
                "model": main.MODEL,
                "strategy": strategy,
                "top_k": main.KB_TOP_K,
                "repeats": repeats,
                "scenarios": {name: list(SCENARIOS[name]) for name in scenarios},
                "chunks": {name: len(indexes[name][0]) for name in scenarios},
                "system": SYSTEM,
            }
            jobs = jobs_for(scenarios, repeats, seed)
            print(f"{len(jobs)} requests to {main.MODEL}, writing to {out}")
            rows = []
            with TestClient(main.app, raise_server_exceptions=False) as client, \
                    open(out / "results.jsonl", "w", encoding="utf-8") as results:
                for done, job in enumerate(jobs, start=1):
                    row = run_one(client, main, job, pages[job["scenario"]], indexes[job["scenario"]], embed)
                    rows.append(row)
                    results.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(f"[{done}/{len(jobs)}] {row['scenario']} {row['question']} {row['condition']}: "
                          f"{'pass' if row['passed'] else 'FAIL'}")
        finally:
            if previous_db is None:
                os.environ.pop("TELEMETRY_DB_PATH", None)
            else:
                os.environ["TELEMETRY_DB_PATH"] = previous_db

    summary = summarize(rows)
    (out / "report.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2), encoding="utf-8")
    (out / "report.md").write_text(report_markdown(meta, summary, rows), encoding="utf-8")
    print(f"Report: {out / 'report.md'}")
    return out

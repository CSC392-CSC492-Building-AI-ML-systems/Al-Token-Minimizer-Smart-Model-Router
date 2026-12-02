"""Run live direct-versus-proxy RAG and answer-cache checks.

Run from the project folder:
    uv run python -m comparison_benchmark

Each case calls Gemini directly for its original question, an exact repeat, and
its paraphrase, then calls the proxy with the same request sequence. The context
mode controls whether the paraphrase uses the original question's retrieved
passages or retrieves its own. Net token savings use provider-reported usage;
compression token estimates are reported separately.

The semantic cache runs at its default distance threshold, recorded in the
report, whatever .env says, so a paraphrase further from its question than that
is a miss, as with the proxy's defaults.

The ``answer_checks`` verify that each direct, generated, and cached answer
contains ``expected_answer_evidence`` (or ``expected_evidence`` when no separate
answer evidence is configured) as a case-insensitive substring. Retrieval
evidence and answer evidence can differ so a correct paraphrase isn't rejected
for omitting a literal from the retrieved passage.

Requires a valid GEMINI_API_KEY and Redis Stack running for semantic-cache
checks. Gemini calls use the free tier when available and consume API quota.
A rate-limited (429) or 5xx call is tried again after RETRY_WAITS, and so is a
direct reply Gemini didn't finish or that lists errors, which the proxy fails
with a 502 not_completed. If a case still fails, the cases before it are saved
anyway, in a report marked ``"complete": false``.

"""

import json
import logging
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from comparison_benchmark.cases import CASES
from comparison_benchmark.setup import FREE_GEMINI_MODEL, setup_gemini, setup_kb

RESULTS_DIR = Path(__file__).parent / "results"
CONTEXT_MODES = ("fixed", "per-question")
# Rate limited or overloaded, by Gemini or the proxy: wait and try again. The
# free tier's per-minute limits are over within a minute.
RETRY_HTTP = {429, 500, 502, 503, 504}
RETRY_WAITS = (10, 30, 60)  # seconds


class ProxyError(RuntimeError):
    def __init__(self, status_code, body):
        super().__init__(f"Proxy request failed with HTTP {status_code}: {body}")
        self.status_code = status_code


class UnfinishedReply(RuntimeError):
    """A direct reply Gemini didn't finish, or that lists errors. Its text and usage
    aren't a baseline: the proxy fails such a reply with a 502 not_completed."""


def _retrying(call):
    """call(), tried again after each of RETRY_WAITS while it fails with RETRY_HTTP
    or UnfinishedReply."""
    for wait in RETRY_WAITS:
        try:
            return call()
        except UnfinishedReply as exc:
            print(f"{exc}, trying again in {wait}s")
            time.sleep(wait)
        except Exception as exc:
            # the SDK's errors have status_code (interactions) or code (models)
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            if status not in RETRY_HTTP:
                raise
            print(f"HTTP {status}, trying again in {wait}s")
            time.sleep(wait)
    return call()


def _direct_answer(client, model, question, system, context, system_instruction=None, case_id=None):
    """Gemini's answer, called directly, with its usage. `case_id` names the case in
    the UnfinishedReply for a reply Gemini didn't finish."""
    from compressor.pipeline import Prompt
    from gemini_parse import reply_text

    prompt = Prompt(question, system, context)

    def create():
        interaction = client.interactions.create(
            model=model,
            input=prompt.render(),
            system_instruction=system if system_instruction is None else system_instruction,
        )
        # The rule gemini_parse.fill_from_interaction applies to the proxy's calls. Only
        # the status goes in the message: the text and the errors can echo the prompt
        status, errors = _get(interaction, "status"), _get(interaction, "errors")
        if status != "completed" or errors:
            raise UnfinishedReply(
                f"Gemini didn't finish the direct answer for case {case_id!r} "
                f"(status {status!r}{', with errors' if errors else ''})"
            )
        return interaction

    interaction = _retrying(create)
    usage = _get(interaction, "usage")
    return {
        "text": reply_text(interaction),
        "usage": {
            "input_tokens": _usage_int(usage, "total_input_tokens"),
            "output_tokens": _usage_int(usage, "total_output_tokens"),
            "thought_tokens": _usage_int(usage, "total_thought_tokens"),
            "cached_tokens": _usage_int(usage, "total_cached_tokens"),
            "total_tokens": _usage_int(usage, "total_tokens"),
        },
    }


def _get(obj, name):
    """obj.name, or obj[name] for a dict, as gemini_parse._get: the SDK hands back a
    plain dict for a reply that doesn't match its schema. None if it's missing."""
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _usage_int(usage, name):
    value = _get(usage, name)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "thought_tokens",
    "cached_tokens",
    "total_tokens",
)


def _sum_usage(usages):
    """Sum a usage field only when every request reported it."""
    return {
        field: (
            sum(usage[field] for usage in usages)
            if usages and all(usage[field] is not None for usage in usages)
            else None
        )
        for field in USAGE_FIELDS
    }


def _net_comparison(baseline_usages, proxy_usages):
    """Compare direct and proxy upstream usage for the same request sequence."""
    baseline = _sum_usage(baseline_usages)
    proxy = _sum_usage(proxy_usages)
    differences = {
        field: (
            baseline[field] - proxy[field]
            if baseline[field] is not None and proxy[field] is not None
            else None
        )
        for field in USAGE_FIELDS
    }
    total_saved = differences["total_tokens"]
    baseline_total = baseline["total_tokens"]
    return {
        "baseline_request_count": len(baseline_usages),
        "proxy_request_count": len(proxy_usages),
        "baseline_usage": baseline,
        "proxy_upstream_usage": proxy,
        "tokens_saved_by_type": differences,
        "net_tokens_saved": total_saved,
        "net_savings_percent": (
            total_saved / baseline_total * 100
            if total_saved is not None and baseline_total
            else None
        ),
    }


def _proxy_request(client, case, question, strategy, cache_mode, retrieved=None):
    """POST /ask, tried again as _retrying does. The proxy retrieves KB chunks before
    it calls Gemini, so a try that failed had added their ids to `retrieved` (run_case's
    list) too: they're taken out again before the next try."""
    retrieved = [] if retrieved is None else retrieved
    start = len(retrieved)

    def post():
        del retrieved[start:]
        response = client.post(
            "/ask",
            json={
                "prompt": question,
                "system": case["system"],
                "kb_strategy": strategy,
                "stages": case.get("compression_stages", []),
                "cache": cache_mode,
            },
        )
        if response.status_code != 200:
            raise ProxyError(response.status_code, response.json())
        return response.json()

    return _retrying(post)


def _compression_savings(uncompressed_tokens, compressed_tokens):
    """Return input-token savings; negative values mean compression grew input."""
    saved = uncompressed_tokens - compressed_tokens
    percent = saved / uncompressed_tokens * 100 if uncompressed_tokens else None
    return {
        "input_tokens_uncompressed": uncompressed_tokens,
        "input_tokens_compressed": compressed_tokens,
        "compression_input_tokens_saved": saved,
        "compression_input_savings_percent": percent,
    }


def _cache_savings(reference_telemetry, exact_hit, semantic_hit):
    """Estimate the Gemini tokens each successful cache replay could have used."""
    reference_total = reference_telemetry["total_tokens"]

    # Exact requests have the same cache key and therefore the same model input
    # settings as the fresh generation. A semantic paraphrase can have different
    # input/output usage, so this uses the fresh generation as an estimate and
    # assumes comparable context and response length. These are gross tokens
    # potentially avoided on the replay requests, based on Gemini's total_tokens
    # for the fresh generation. This excludes local KB retrieval and direct
    # baseline calls, and is not net savings for the run because the
    # cache-filling generation was still performed.
    exact_saved = reference_total if exact_hit and reference_total is not None else (
        None if exact_hit else 0
    )
    semantic_saved = reference_total if semantic_hit and reference_total is not None else (
        None if semantic_hit else 0
    )
    total_saved = (
        exact_saved + semantic_saved
        if exact_saved is not None and semantic_saved is not None
        else None
    )

    return {
        "cache_savings_reference_usage": {
            "input_tokens": reference_telemetry["input_tokens_reported"],
            "output_tokens": reference_telemetry["output_tokens"],
            "thought_tokens": reference_telemetry["thought_tokens"],
            "total_tokens": reference_total,
        },
        "exact_cache_potential_tokens_saved": exact_saved,
        "semantic_cache_potential_tokens_saved": semantic_saved,
        "cache_potential_tokens_saved_total": total_saved,
    }


def _contains_expected_evidence(answer, evidence):
    expected = (evidence,) if isinstance(evidence, str) else evidence
    answer = answer.casefold()
    return all(item.casefold() in answer for item in expected)


def run_case(
    case, direct_client, model, strategy, metadata, proxy_client, main,
    context_mode="fixed", index=None,
):
    """Run one case against direct Gemini and the proxy's exact/semantic caches.

    Passages come from `index` (setup_kb's), or the server's KB index if it's None.
    """
    from compressor.pipeline import Chunk
    from kb.retrieve import retrieve

    if context_mode not in CONTEXT_MODES:
        raise ValueError(f"Unknown context mode {context_mode!r}; expected one of {CONTEXT_MODES}")

    passages = retrieve(case["question"], k=main.KB_TOP_K, strategy=strategy, index=index)
    if not passages:
        raise RuntimeError(f"KB returned no passages for case {case['id']!r}")

    passage_ids = [passage["id"] for passage in passages]
    context = tuple(Chunk(passage["text"], passage["id"]) for passage in passages)
    retrieved_text = "\n".join(chunk.text for chunk in context)
    if not _contains_expected_evidence(retrieved_text, case["expected_evidence"]):
        raise RuntimeError(
            f"Retrieved passages for case {case['id']!r} lack expected evidence "
            f"{case['expected_evidence']!r}; passages={passage_ids}"
        )

    if context_mode == "per-question":
        paraphrase_passages = retrieve(
            case["paraphrase"], k=main.KB_TOP_K, strategy=strategy, index=index
        )
        if not paraphrase_passages:
            raise RuntimeError(f"KB returned no passages for paraphrase in case {case['id']!r}")
    else:
        paraphrase_passages = passages

    paraphrase_passage_ids = [passage["id"] for passage in paraphrase_passages]
    paraphrase_context = tuple(
        Chunk(passage["text"], passage["id"]) for passage in paraphrase_passages
    )
    paraphrase_retrieved_text = "\n".join(
        chunk.text for chunk in paraphrase_context
    )
    if not _contains_expected_evidence(
        paraphrase_retrieved_text, case["expected_evidence"]
    ):
        raise RuntimeError(
            f"Retrieved passages for paraphrase in case {case['id']!r} lack expected "
            f"evidence {case['expected_evidence']!r}; passages={paraphrase_passage_ids}"
        )

    soft_output_limit = main.DEFAULT_SOFT_OUTPUT_LIMIT
    direct_system_instruction = case["system"]
    if soft_output_limit is not None:
        hint = main.length_hint(soft_output_limit)
        direct_system_instruction = (
            f"{case['system']}\n\n{hint}" if case["system"] else hint
        )

    baseline = _direct_answer(
        direct_client,
        model,
        case["question"],
        case["system"],
        context,
        system_instruction=direct_system_instruction,
        case_id=case["id"],
    )
    baseline_exact_repeat = _direct_answer(
        direct_client,
        model,
        case["question"],
        case["system"],
        context,
        system_instruction=direct_system_instruction,
        case_id=case["id"],
    )
    paraphrase_baseline = _direct_answer(
        direct_client,
        model,
        case["paraphrase"],
        case["system"],
        paraphrase_context,
        system_instruction=direct_system_instruction,
        case_id=case["id"],
    )

    original_retrieve = main.retrieve
    retrieved_for_proxy = []

    def benchmark_retrieve(question, k, strategy):
        if context_mode == "fixed":
            hits = passages[:k]
        else:
            hits = retrieve(question, k=k, strategy=strategy, index=index)
        retrieved_for_proxy.extend(hit["id"] for hit in hits)
        return hits

    main.retrieve = benchmark_retrieve
    try:
        generated = _proxy_request(
            proxy_client, case, case["question"], strategy, "refresh", retrieved_for_proxy
        )
        if not generated["text"].strip():
            # not cached, so the exact repeat would be generated again and fail as a miss
            raise RuntimeError(f"The proxy's answer for case {case['id']!r} is blank, so it isn't cached")
        exact = _proxy_request(
            proxy_client, case, case["question"], strategy, "use", retrieved_for_proxy
        )
        semantic = _proxy_request(
            proxy_client, case, case["paraphrase"], strategy, "use", retrieved_for_proxy
        )
    finally:
        main.retrieve = original_retrieve

    proxy_telemetry = {}
    for request_name, response in (
        ("generated", generated),
        ("exact", exact),
        ("semantic", semantic),
    ):
        request_id = response.get("request_id")
        if not request_id:
            raise RuntimeError(f"Proxy {request_name} response did not include a request ID")
        telemetry_rows = main.db.fetch_requests(request_id=request_id)
        if len(telemetry_rows) != 1:
            raise RuntimeError(
                f"Expected telemetry for {request_name} request {request_id!r}, "
                f"found {len(telemetry_rows)} rows"
            )
        proxy_telemetry[request_name] = telemetry_rows[0]

    generated_telemetry = proxy_telemetry["generated"]
    raw_tokens = generated_telemetry["input_tokens_raw"]
    compressed_tokens = generated_telemetry["input_tokens_compressed"]
    if raw_tokens is None or compressed_tokens is None:
        raise RuntimeError("Proxy telemetry is missing CompressorService input-token counts")

    # These counts come from CompressorService using GeminiTokenCounter for the
    # selected model. They include the rendered question+KB context and system
    # prompt. Their difference estimates input-only compression savings under
    # the assumption that all other request settings are unchanged; it does not
    # count output/thought tokens or any savings from cache hits.
    compression_metrics = _compression_savings(raw_tokens, compressed_tokens)

    answer_evidence = case.get("expected_answer_evidence", case["expected_evidence"])
    answer_checks = {
        "direct": _contains_expected_evidence(
            baseline["text"], answer_evidence
        ),
        "direct_exact_repeat": _contains_expected_evidence(
            baseline_exact_repeat["text"], answer_evidence
        ),
        "direct_paraphrase": _contains_expected_evidence(
            paraphrase_baseline["text"], answer_evidence
        ),
        "proxy_generated": _contains_expected_evidence(
            generated["text"], answer_evidence
        ),
        "exact_hit": _contains_expected_evidence(exact["text"], answer_evidence),
        "semantic_hit": _contains_expected_evidence(
            semantic["text"], answer_evidence
        ),
    }

    expected_proxy_passage_ids = (
        passage_ids * 3
        if context_mode == "fixed"
        else passage_ids * 2 + paraphrase_passage_ids
    )
    if retrieved_for_proxy != expected_proxy_passage_ids:
        raise AssertionError(
            "Proxy retrieval differed from the benchmark's expected context sequence: "
            f"{retrieved_for_proxy} != {expected_proxy_passage_ids}"
        )
    if exact["cache_hit"] != "exact":
        raise AssertionError(f"Expected exact cache hit, got {exact['cache_hit']!r}")
    if generated["cache_status"] != "refresh":
        raise AssertionError(f"Expected fresh proxy generation, got {generated['cache_status']!r}")

    cache_savings = _cache_savings(
        generated_telemetry,
        exact_hit=exact["cache_hit"] == "exact",
        semantic_hit=semantic["cache_hit"] == "semantic",
    )
    net_comparison = _net_comparison(
        [baseline["usage"], baseline_exact_repeat["usage"], paraphrase_baseline["usage"]],
        [
            {
                "input_tokens": row["input_tokens_reported"],
                "output_tokens": row["output_tokens"],
                "thought_tokens": row["thought_tokens"],
                "cached_tokens": row["cached_tokens"],
                "total_tokens": row["total_tokens"],
            }
            for row in (
                proxy_telemetry["generated"],
                proxy_telemetry["exact"],
                proxy_telemetry["semantic"],
            )
        ],
    )

    result = {
        "case_id": case["id"],
        "model": model,
        "kb_version": metadata["kb_version"],
        "context_mode": context_mode,
        "expected_retrieval_evidence": case["expected_evidence"],
        "expected_answer_evidence": answer_evidence,
        "passage_ids": passage_ids,
        "paraphrase_passage_ids": paraphrase_passage_ids,
        "compression_stages": case.get("compression_stages", []),
        **compression_metrics,
        **cache_savings,
        "net_comparison": net_comparison,
        "baseline_output": baseline["text"],
        "baseline_exact_repeat_output": baseline_exact_repeat["text"],
        "paraphrased_baseline_output": paraphrase_baseline["text"],
        "proxy_output": generated["text"],
        "exact_cache_hit": exact["cache_hit"] == "exact",
        "exact_cache_status": exact["cache_status"],
        "semantic_cache_hit": semantic["cache_hit"] == "semantic",
        "semantic_cache_status": semantic["cache_status"],
        "answer_checks": answer_checks,
    }
    print(f"\nCase: {case['id']}")
    print(f"Context mode: {context_mode}")
    print(f"Question passages: {', '.join(passage_ids)}")
    print(f"Paraphrase passages: {', '.join(paraphrase_passage_ids)}")
    print(f"Direct answer: {baseline['text']}")
    print(f"Direct exact-repeat answer: {baseline_exact_repeat['text']}")
    print(f"Direct paraphrase answer: {paraphrase_baseline['text']}")
    print(f"Proxy answer: {generated['text']} (cache={generated['cache_status']})")
    print(
        f"Compression input tokens: {raw_tokens} -> {compressed_tokens}; "
        f"saved {compression_metrics['compression_input_tokens_saved']} "
        f"({compression_metrics['compression_input_savings_percent']:.1f}%)"
        if compression_metrics["compression_input_savings_percent"] is not None
        else f"Compression input tokens: {raw_tokens} -> {compressed_tokens}; savings percentage unavailable"
    )
    print(f"Compression stages: {case.get('compression_stages', [])}")
    print(
        "Potential cache tokens saved: "
        f"exact={cache_savings['exact_cache_potential_tokens_saved']}, "
        f"semantic={cache_savings['semantic_cache_potential_tokens_saved']}, "
        f"total={cache_savings['cache_potential_tokens_saved_total']}"
    )
    print(
        "Net model tokens saved (direct baseline - proxy upstream): "
        f"{net_comparison['net_tokens_saved']} "
        f"({net_comparison['net_savings_percent']}%)"
    )
    print(
        "Exact-cache hit: "
        f"{'yes' if exact['cache_hit'] == 'exact' else 'no'} "
        f"(status={exact['cache_status']})"
    )
    print(
        "Semantic-cache hit: "
        f"{'yes' if semantic['cache_hit'] == 'semantic' else 'no'} "
        f"(status={semantic['cache_status']})"
    )
    print(f"Evidence checks: {answer_checks}")
    return result


def run(context_mode="fixed"):
    """Prepare the KB and clients, then run every case in CASES."""
    if context_mode not in CONTEXT_MODES:
        raise ValueError(f"Unknown context mode {context_mode!r}; expected one of {CONTEXT_MODES}")

    from cache.semantic import DEFAULT_DISTANCE_THRESHOLD
    from dotenv import load_dotenv

    load_dotenv()
    environment_settings = (
        "CACHE_ENABLED",
        "EXACT_CACHE_ENABLED",
        "SEMANTIC_CACHE_ENABLED",
        "SEMANTIC_CACHE_DISTANCE_THRESHOLD",
    )
    previous_environment = {name: os.environ.get(name) for name in environment_settings}
    for name in environment_settings[:3]:
        os.environ[name] = "true"
    # The proxy's default, not .env's, so reports from different machines compare
    os.environ["SEMANTIC_CACHE_DISTANCE_THRESHOLD"] = str(DEFAULT_DISTANCE_THRESHOLD)

    direct_client, model = setup_gemini()
    if model != FREE_GEMINI_MODEL:
        raise RuntimeError(f"Unexpected benchmark model: {model}")
    metadata, vectors = setup_kb()
    strategy = metadata["strategy"]

    results = []
    try:
        _run_cases(direct_client, model, strategy, metadata, context_mode, results, index=(metadata, vectors))
    except BaseException as exc:  # Ctrl+C too
        if results:  # those calls are paid for
            failed_case = CASES[len(results)]["id"] if len(results) < len(CASES) else None
            _save_report(results, model, strategy, metadata, DEFAULT_DISTANCE_THRESHOLD, context_mode,
                         error=f"{type(exc).__name__}: {exc}", failed_case=failed_case)
        raise
    else:
        _save_report(results, model, strategy, metadata, DEFAULT_DISTANCE_THRESHOLD, context_mode)
        return results
    finally:
        for name, value in previous_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _save_report(
    results, model, strategy, metadata, distance_threshold,
    context_mode="fixed", error=None, failed_case=None,
):
    """Write chart-friendly JSON to a unique, persistent folder for this run.

    `distance_threshold` is the semantic cache's threshold the cases ran at.
    `error` is set when the run stopped early: `results` are the cases before it
    (`failed_case`, None if it happened after the last one).
    """
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_%fZ")
    output_dir = RESULTS_DIR / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "report_version": 6,
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "context_mode": context_mode,
        "semantic_cache_distance_threshold": distance_threshold,
        "kb": {
            "version": metadata["kb_version"],
            "strategy": strategy,
        },
        "complete": error is None,
        "error": error,
        "failed_case": failed_case,
        "cases": results,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"JSON report: {report_path}" if error is None else
          f"Stopped early, JSON report of the {len(results)} cases that finished: {report_path}")
    return report_path


def _run_cases(direct_client, model, strategy, metadata, context_mode, results, index=None):
    """Initialize an isolated proxy runtime and execute all configured cases,
    adding each one's result to `results` as it finishes. See run_case for `index`."""
    with tempfile.TemporaryDirectory(prefix="rag-comparison-") as temp_dir:
        import log_setup

        previous_log_dir = log_setup.LOG_DIR
        previous_db_path = os.environ.get("TELEMETRY_DB_PATH")
        log_setup.LOG_DIR = Path(temp_dir) / "logs"
        os.environ["TELEMETRY_DB_PATH"] = str(Path(temp_dir) / "telemetry.db")
        try:
            import main
            from fastapi.testclient import TestClient
            from response_cache import ResponseCache

            if main.MODEL != model:
                raise RuntimeError(f"Proxy model is {main.MODEL}, expected {model}")
            if not main.SEMANTIC_CACHE_ENABLED:
                raise RuntimeError("Semantic cache is disabled; enable it before importing the proxy")

            # Fail before paying for model calls if Redis is unavailable.
            from cache import semantic as semantic_cache
            from redis.exceptions import ConnectionError as RedisConnectionError
            from redis.exceptions import TimeoutError as RedisTimeoutError

            try:
                semantic_cache.warm_up()
            except (RedisConnectionError, RedisTimeoutError) as exc:  # not there, or not answering
                raise RuntimeError(
                    "Semantic-cache check needs Redis Stack; start it from project with `docker compose up -d`"
                ) from exc

            previous_response_cache = main.response_cache
            main.response_cache = ResponseCache(
                max_entries=previous_response_cache.max_entries,
                ttl_seconds=previous_response_cache.ttl_seconds,
                max_entry_bytes=previous_response_cache.max_entry_bytes,
                enabled=True,
            )
            try:
                with TestClient(main.app, raise_server_exceptions=False) as proxy_client:
                    run_id = uuid.uuid4().hex
                    for case in CASES:
                        scoped_case = {
                            **case,
                            "system": (
                                f"{case['system']}\n"
                                f"Ignore this benchmark-run identifier: {run_id}."
                            ),
                        }
                        results.append(
                            run_case(
                                scoped_case,
                                direct_client,
                                model,
                                strategy,
                                metadata,
                                proxy_client,
                                main,
                                context_mode,
                                index=index,
                            )
                        )
                    return results
            finally:
                main.response_cache.clear()
                main.response_cache = previous_response_cache
        finally:
            root = logging.getLogger()
            temp_log = (log_setup.LOG_DIR / log_setup.LOG_FILE_NAME).resolve()
            for handler in list(root.handlers):
                base_filename = getattr(handler, "baseFilename", None)
                if base_filename and Path(base_filename).resolve() == temp_log:
                    root.removeHandler(handler)
                    handler.close()
            log_setup.LOG_DIR = previous_log_dir
            if previous_db_path is None:
                os.environ.pop("TELEMETRY_DB_PATH", None)
            else:
                os.environ["TELEMETRY_DB_PATH"] = previous_db_path


if __name__ == "__main__":
    run()

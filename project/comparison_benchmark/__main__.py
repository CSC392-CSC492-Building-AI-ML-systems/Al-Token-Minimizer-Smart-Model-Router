"""Single-turn RAG baseline-versus-proxy comparison benchmark.

The package is split by responsibility:
    * setup.py prepares the KB index and Gemini client.
    * cases.py defines the benchmark questions.
    * run.py executes direct, proxy, exact-cache and semantic-cache calls.

Run from the project folder with:
    uv run python -m comparison_benchmark

Use ``--context-mode per-question`` to retrieve independently for the original
question and its paraphrase. The default ``fixed`` mode reuses the original
question's passages for both proxy requests.

Each run saves chart-friendly JSON under comparison_benchmark/results/<run>/report.json.
"""

import argparse

from comparison_benchmark.run import CONTEXT_MODES, run


def main():
    """Run the benchmark and document fields written to each report.

    Top-level report fields:
    - ``report_version``: Version of the JSON report schema.
    - ``run_id``: Unique identifier and output-folder name for this run.
    - ``generated_at``: UTC timestamp when the report was created.
    - ``model``: Gemini model used by both direct and proxy requests.
    - ``context_mode``: Whether KB passages are fixed or retrieved per question.
    - ``semantic_cache_distance_threshold``: Distance threshold the semantic
      cache ran at for every case: its default, whatever .env says.
    - ``kb``: KB index metadata, with ``version`` as the corpus hash and
      ``strategy`` as the chunking/retrieval strategy.
    - ``complete``: False if the run stopped early; ``cases`` then has the
      cases that finished before it.
    - ``error``: What stopped it (the exception's type and message), else null.
    - ``failed_case``: The ``case_id`` it stopped at, else null.
    - ``cases``: Results and measured usage for each configured test case.

    Per-case fields:
    - ``case_id``: Stable identifier for the test case.
    - ``model``: Model used for this case.
    - ``kb_version``: Corpus hash associated with the case's KB index.
    - ``context_mode``: Retrieval mode used for this case.
    - ``expected_retrieval_evidence``: Text that must occur in retrieved KB passages.
    - ``expected_answer_evidence``: Text checked for in each returned answer.
    - ``passage_ids``: IDs of the chunks retrieved for the original question.
    - ``paraphrase_passage_ids``: IDs of chunks used for the paraphrase.
    - ``compression_stages``: Compression stages applied to proxy prompts.
    - ``input_tokens_uncompressed``: Estimated input tokens before compression.
    - ``input_tokens_compressed``: Estimated input tokens after compression.
    - ``compression_input_tokens_saved``: Uncompressed minus compressed input tokens.
    - ``compression_input_savings_percent``: Percentage of estimated input tokens saved.
    - ``cache_savings_reference_usage``: Fresh proxy generation usage used for cache estimates.
    - ``exact_cache_potential_tokens_saved``: Estimated model tokens avoided by the exact replay.
    - ``semantic_cache_potential_tokens_saved``: Estimated model tokens avoided by the paraphrase replay.
    - ``cache_potential_tokens_saved_total``: Sum of the two potential cache estimates when known.
    - ``net_comparison``: Measured direct-versus-proxy upstream usage for the matched request sequence.
    - ``baseline_output``: Direct-model answer to the original question.
    - ``baseline_exact_repeat_output``: Direct-model answer to a repeated original question.
    - ``paraphrased_baseline_output``: Direct-model answer to the paraphrase.
    - ``proxy_output``: Proxy answer from the fresh original-question generation.
    - ``exact_cache_hit``: Whether the exact replay was served by the exact cache.
    - ``exact_cache_status``: Proxy cache status for the exact replay request.
    - ``semantic_cache_hit``: Whether the paraphrase was served by the semantic cache.
    - ``semantic_cache_status``: Proxy cache status for the paraphrase request.
    - ``answer_checks``: Boolean expected-evidence checks for direct, generated, and cached answers.

    Nested usage fields:
    - ``cache_savings_reference_usage`` has ``input_tokens``, ``output_tokens``,
      ``thought_tokens``, and ``total_tokens`` from the fresh proxy generation.
    - Each usage object in ``net_comparison`` has those four token counts plus
      ``cached_tokens``; unavailable values remain null.
    - ``net_comparison.baseline_request_count`` and ``proxy_request_count`` give
      the calls included in each total.
    - ``net_comparison.tokens_saved_by_type`` is baseline usage minus proxy
      upstream usage for each token category.
    - ``net_comparison.net_tokens_saved`` and ``net_savings_percent`` are the
      total-token difference and its percentage of baseline usage.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--context-mode",
        choices=CONTEXT_MODES,
        default="fixed",
        help="use original-question context for all requests, or retrieve per question",
    )
    args = parser.parse_args()
    run(context_mode=args.context_mode)


main()

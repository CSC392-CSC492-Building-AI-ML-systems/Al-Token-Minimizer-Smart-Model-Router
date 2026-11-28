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

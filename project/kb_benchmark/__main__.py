"""uv run python -m kb_benchmark [--scenarios 1-page 2-pages] [--repeats 2] (see run.py)."""

import argparse

from kb.chunk import CHUNKERS
from kb_benchmark.cases import SCENARIOS
from kb_benchmark.run import run

parser = argparse.ArgumentParser(description="Compare uploading pages to the KB with pasting them into the prompt.")
parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
parser.add_argument("--repeats", type=int, default=2, help="times each question is asked per condition (default 2)")
parser.add_argument("--strategy", choices=list(CHUNKERS), help="KB chunking strategy (default: the KB's default)")
args = parser.parse_args()
run(scenarios=args.scenarios, repeats=args.repeats, strategy=args.strategy)

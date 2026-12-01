"""Find the chunks that best match a question.

Run from the project folder:
    uv run python -m kb.retrieve "how do I read a query parameter?"
    uv run python -m kb.retrieve --strategy token "how do I read a query parameter?"
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from kb.chunk import CHUNKERS, DEFAULT_STRATEGY
from kb.embed import INDEX_DIR, get_model
from kb.load import kb_version, load_corpus

logger = logging.getLogger(__name__)

_indexes = {}  # strategy -> (stamp of its index.json, (meta, vectors)), filled by get_index


class DamagedIndexError(FileNotFoundError, RuntimeError):
    """Index files that can't be used: cut short, or index.npy and index.json from
    different builds. Rebuilding the index fixes it, so it's a FileNotFoundError: code
    that handles a missing index handles a damaged one the same way. It's also a
    RuntimeError, which the row check raised before."""


def load_index(strategy=DEFAULT_STRATEGY, index_dir=None):
    index_dir = INDEX_DIR if index_dir is None else index_dir
    folder = Path(index_dir) / strategy
    if not (folder / "index.json").exists():
        raise FileNotFoundError(
            f"no {strategy} index in {index_dir}, build it with: uv run python -m kb.embed --strategy {strategy}"
        )
    try:
        meta = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        vectors = np.load(folder / "index.npy")
    except (ValueError, EOFError) as exc:  # e.g. JSONDecodeError, or EOFError for an empty index.npy
        raise DamagedIndexError(f"the {strategy} index in {index_dir} can't be read ({exc}), rebuild it") from exc
    if len(vectors) != len(meta["chunks"]):  # a rebuild stopped between its two renames, or read between them
        raise DamagedIndexError(f"the {strategy} index files don't match, rebuild it or try again")
    return meta, vectors


def _stamp(strategy):
    """Changes when a build saves the index: index.json is renamed into place last."""
    try:
        info = (Path(INDEX_DIR) / strategy / "index.json").stat()
    except FileNotFoundError:
        return None
    return info.st_ino, info.st_mtime_ns, info.st_size


def get_index(strategy=DEFAULT_STRATEGY):
    """The saved index, loaded on first use and again after a build replaces it, also a
    build in another process (another server worker, python -m kb.embed). Warns if
    the corpus changed since it was built."""
    stamp = _stamp(strategy)  # before reading, so an index saved meanwhile is read next time
    cached = _indexes.get(strategy)
    if cached is None or cached[0] != stamp:
        meta, vectors = load_index(strategy)
        if meta["kb_version"] != kb_version(load_corpus()):
            logger.warning(
                "The %s index is out of date, rebuild it with: uv run python -m kb.embed --strategy %s",
                strategy, strategy,
            )
        cached = _indexes[strategy] = stamp, (meta, vectors)
    return cached[1]


def retrieve(question, k=3, strategy=DEFAULT_STRATEGY, index=None):
    """The top k chunks, best first. Each has its id, page, text and score."""
    meta, vectors = index or get_index(strategy)
    query = get_model().encode([question], normalize_embeddings=True)[0]
    scores = vectors @ query  # cosine similarity, higher is closer
    best = np.argsort(scores)[::-1][:k]
    return [{**meta["chunks"][i], "score": float(scores[i])} for i in best]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show the chunks closest to a question.")
    parser.add_argument("question", nargs="*")
    parser.add_argument("--strategy", choices=list(CHUNKERS), default=DEFAULT_STRATEGY)
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    if args.k < 1:  # 0 would show no chunks, and -1 every chunk but the worst match
        parser.error("-k must be at least 1")
    question = " ".join(args.question) or "How do I read a query parameter?"
    print(f"Q: {question}  ({args.strategy} chunks)\n")
    for hit in retrieve(question, k=args.k, strategy=args.strategy):
        print(f"{hit['score']:.3f}  {hit['id']}  ({hit['tokens']} tokens)")
        print("      " + hit["text"][:150].replace("\n", " ") + "...\n")

"""Embed the chunks and save an index for each chunking strategy.

Run from the project folder:
    uv run python -m kb.embed                   # default strategy (semantic)
    uv run python -m kb.embed --strategy token  # or sliding, or all
"""

import argparse
import errno
import json
import os
import threading
from pathlib import Path

import numpy as np
from filelock import FileLock, Timeout  # installed with sentence-transformers (huggingface_hub and torch use it)

from kb.chunk import CHUNKERS, DEFAULT_STRATEGY, chunk_pages
from kb.load import kb_version, load_corpus

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # same model as the semantic cache
INDEX_DIR = Path(__file__).parent / "index"

_model = None
_model_lock = threading.Lock()


def get_model():
    """Load the embedding model once. The first load takes a few seconds; calls made
    meanwhile (the server runs requests in parallel threads) wait for it."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def build_index(strategy=DEFAULT_STRATEGY, index_dir=INDEX_DIR, folders=None):
    """Save vectors to index.npy and chunk details to index.json, in index/<strategy>/.
    `folders` are the page folders, by default the KB's (see load_corpus).

    Builds of the same index take turns, also in different processes (server
    workers, python -m kb.embed): a build waits for the one before it to finish,
    then reads the pages, so the last build has the latest pages."""
    chunker = CHUNKERS[strategy]()
    out = Path(index_dir) / strategy
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / "build.lock"):
        pages = load_corpus(folders)
        chunks = chunk_pages(pages, chunker)
        # normalized, so a dot product is the cosine similarity
        vectors = get_model().encode([c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False)
        meta = {
            "kb_version": kb_version(pages),
            "model": EMBEDDING_MODEL,
            "strategy": strategy,
            "settings": vars(chunker),
            "chunks": [
                {"id": c.id, "page": c.page, "page_sha256": c.page_sha256, "tokens": c.tokens, "text": c.text}
                for c in chunks
            ],
        }
        # Write to temporary files, then rename over the old ones, so the server never
        # reads a half-written index while /kb rebuilds it.
        with open(out / "index.npy.tmp", "wb") as f:
            np.save(f, np.asarray(vectors, dtype=np.float32))
        (out / "index.json.tmp").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(out / "index.npy.tmp", out / "index.npy")
        os.replace(out / "index.json.tmp", out / "index.json")
    return meta, vectors


def building(index_dir=INDEX_DIR):
    """Whether an index in index_dir is being built now, in this or another process."""
    for lock in Path(index_dir).glob("*/build.lock"):  # only ones a build made, so this creates no files
        if _held(lock):
            return True
    return False


def _held(lock):
    """Whether a build holds the lock. Checks take a shared lock, so checks made at the
    same time (status() runs in parallel threads and workers) don't take each other for
    a build, and they need no write access to a lock file another account made."""
    if fcntl is None:  # Windows: take the lock instead, waiting out another check's brief hold
        try:
            with FileLock(lock, timeout=0.05, poll_interval=0.01):
                return False
        except Timeout:
            return True
        except OSError:  # e.g. another account's lock file, which this one can't open for writing
            return False
    try:
        fd = os.open(lock, os.O_RDONLY)
    except OSError:  # e.g. not readable, so there's no telling
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)  # a build holds it exclusively (FileLock uses flock)
    except OSError as exc:
        return exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES)  # some file systems say EACCES
    finally:
        os.close(fd)
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the knowledge-base index.")
    parser.add_argument("--strategy", choices=[*CHUNKERS, "all"], default=DEFAULT_STRATEGY)
    args = parser.parse_args()
    # The semantic chunker imports kb.embed. Build through that copy of this file,
    # or `python -m kb.embed` loads the embedding model a second time for it.
    from kb import embed

    for strategy in CHUNKERS if args.strategy == "all" else [args.strategy]:
        meta, vectors = embed.build_index(strategy)
        print(f"{strategy:<9} {len(meta['chunks'])} chunks embedded, KB version {meta['kb_version'][:12]}")
    print(f"saved to {INDEX_DIR}/")

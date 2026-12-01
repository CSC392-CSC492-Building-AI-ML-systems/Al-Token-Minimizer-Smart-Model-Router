"""Embed the chunks and save an index for each chunking strategy.

Run from the project folder:
    uv run python -m kb.embed                   # default strategy (semantic)
    uv run python -m kb.embed --strategy token  # or sliding, or all
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from filelock import FileLock  # installed with sentence-transformers (huggingface_hub and torch use it)

from kb.chunk import CHUNKERS, DEFAULT_STRATEGY, chunk_pages
from kb.load import kb_version, load_corpus

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # same model as the semantic cache
INDEX_DIR = Path(__file__).parent / "index"

_model = None


def get_model():
    """Load the embedding model once. The first load takes a few seconds."""
    global _model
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

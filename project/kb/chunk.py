"""Split pages into chunks. There are three strategies: token, sliding and semantic.

Run from the project folder to compare them:
    uv run python -m kb.chunk
"""

import re
from dataclasses import dataclass
from typing import Protocol

from kb.load import load_corpus

# a line that starts with a code fence: ``` or ~~~, or longer, and the language word after it, if any. As in
# Markdown, ``` with another ` after it on the line is inline code, like ```js```, not a fence. (?=[^`]*$)
# rather than (?!.*`), which reads the rest of the line again for each shorter run of ` it tries
_FENCE = re.compile(r"\s*(`{3,}(?=[^`]*$)|~{3,})\s*\S*")


@dataclass(frozen=True)
class Chunk:
    id: str  # page name plus position, e.g. tutorial-body.md#2
    page: str
    page_sha256: str
    text: str
    tokens: int


class Chunker(Protocol):
    def split(self, text: str) -> list[str]: ...


def count_tokens(text: str) -> int:
    # counts words for now, close enough until we need exact Gemini counts
    return len(text.split())


def _join(pieces):
    return "\n\n".join(pieces)


def _paragraphs(lines):
    """(paragraph, False) pairs, split at blank lines."""
    result, current = [], []
    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            result.append(("\n".join(current), False))
            current = []
    if current:
        result.append(("\n".join(current), False))
    return result


def _closes(line, fence):
    """Whether line closes the code block opened by fence: only its character, at least as many."""
    mark = line.strip()
    return len(mark) >= len(fence) and mark == fence[0] * len(mark)


def blocks(text: str) -> list[tuple[str, bool]]:
    """Split text into (block, is_code) pairs. Code blocks stay whole even with blank lines.

    As in Markdown, a code block starts at a fence of ``` or ~~~ (or longer) and ends
    at a fence of the same character, at least as long, with nothing after it, and a
    ``` line with another ` on it is inline code, not a fence. A ``` block that's never
    closed runs to the end of the page. A ~~~ fence that's never closed is a line of
    prose, and the fences after it still count. A text page's lines of ~ (separators,
    heading underlines) pair up the same way, and what's between two of them is code,
    as Markdown reads it. Nothing here guesses which are underlines: units() splits a
    code block longer than a chunk, so a misread costs some text kept as lines of code,
    never an unbounded chunk.
    """
    # a byte order mark (from a file saved with one) would hide a fence or heading on the first line
    lines = text.removeprefix("\ufeff").splitlines()
    # for each line, the longest line of only ~ after it: a ~~~ fence is closed if that's at least as
    # long. Worked out once, from the end, as looking ahead from each fence would read the rest of the
    # page again for each one that isn't closed.
    longest_after, longest = [0] * len(lines), 0
    for i in range(len(lines) - 1, -1, -1):
        longest_after[i] = longest
        mark = lines[i].strip()
        if mark and not mark.strip("~"):
            longest = max(longest, len(mark))

    result, prose, code, fence = [], [], [], None  # fence: the opening fence of the code block we're in
    for i, line in enumerate(lines):
        if fence is None:
            opening = _FENCE.match(line)
            if opening and opening[1][0] == "~" and longest_after[i] < len(opening[1]):
                opening = None  # a ~~~ fence that's never closed
            if opening:
                result += _paragraphs(prose)  # the opening fence ends the paragraph before it
                prose, code, fence = [], [line], opening[1]
            else:
                prose.append(line)
            continue
        code.append(line)
        if _closes(line, fence):
            result.append(("\n".join(code), True))
            code, fence = [], None
    if fence is not None:  # a ``` block that's never closed runs to the end of the page
        result.append(("\n".join(code), True))
    return result + _paragraphs(prose)


def _code_pieces(block, max_tokens):
    """A code block split between lines into pieces of at most max_tokens, filled in order.

    Each piece is a code block too: the first starts with the block's opening fence line,
    the later ones with its fence and language word only (```python, say), and each ends
    with its closing fence, if it has one. The fences count toward max_tokens. A line too
    long for a piece is split on words, as a long paragraph is, and so is an opening line
    too long for one (a line of text that starts with a fence).
    """
    lines = block.split("\n")
    opening = _FENCE.match(lines[0])
    end = len(lines) - 1 if len(lines) > 1 and _closes(lines[-1], opening[1]) else len(lines)
    header, body, closing = opening[0], lines[1:end], lines[end:]
    # later pieces repeat only the header, not the rest of the opening line: when that line is text that
    # starts with a fence, it can be long, and every piece would be a copy of it
    room = max(1, max_tokens - count_tokens("\n".join([header] + closing)))  # at least a word a piece
    left = count_tokens(header) + room  # the first piece has the opening line instead of the header
    words = lines[0].split()
    if len(words) > left:  # too long for a piece: the rest of it goes on the next pieces
        lines[0], body = " ".join(words[:left]), [" ".join(words[left:])] + body
    pieces, current, left, has_code = [], [lines[0]], left - count_tokens(lines[0]), False
    for line in body:
        words, start = line.split(), 0
        if len(words) > left and has_code:  # doesn't fit: a new piece (a blank line, with no words, always fits)
            pieces.append(current)
            current, left, has_code = [header], room, False
        while len(words) - start > left:  # more than a piece with no code yet has room for: fill it, on words
            if left:
                current.append(" ".join(words[start : start + left]))
            pieces.append(current)
            current, start, left = [header], start + left, room
        current.append(" ".join(words[start:]) if start else line)
        left -= len(words) - start
        has_code = has_code or bool(words)
    pieces.append(current)
    return ["\n".join(piece + closing) for piece in pieces]


def units(text: str, max_tokens: int) -> list[str]:
    """The pieces all three strategies build chunks from.

    Paragraphs longer than max_tokens are split on words, and code blocks longer than
    max_tokens between lines, each piece keeping the block's fences (see _code_pieces).
    Headings (lines of their own that start with #) go in front of the block after
    them, as many as fit in a quarter of max_tokens (at least a word): the ones before
    a heading that doesn't fit are a piece of their own. A line starting with # that's
    longer than that is text. So every piece is at most max_tokens, plus that quarter
    in headings, whatever the page's lines of ~ or ``` mean. (A code piece's fences
    take up to 3 words, and it takes a word of code even if a max_tokens of 3 or less
    leaves no room for one.)
    """
    # real headings are much shorter: the shipped pages' longest run of them is 16 words
    most = max(1, max_tokens // 4)
    result, headings, heading_tokens = [], [], 0
    for block, is_code in blocks(text):
        tokens = count_tokens(block)
        if not is_code and block.startswith("#") and "\n" not in block and tokens <= most:
            if heading_tokens + tokens > most:
                result.append(_join(headings))
                headings, heading_tokens = [], 0
            headings.append(block)
            heading_tokens += tokens
            continue
        if tokens <= max_tokens:
            pieces = [block]
        elif is_code:
            pieces = _code_pieces(block, max_tokens)
        else:
            words = block.split()
            pieces = [" ".join(words[i : i + max_tokens]) for i in range(0, len(words), max_tokens)]
        if headings:
            pieces[0] = _join(headings + [pieces[0]])
            headings, heading_tokens = [], 0
        result += pieces
    if headings:  # headings at the very end of the page
        result.append(_join(headings))
    return result


class TokenChunker:
    """Fills each chunk up to max_tokens, with no overlap."""

    def __init__(self, max_tokens: int = 200):
        self.max_tokens = max_tokens

    def split(self, text: str) -> list[str]:
        chunks, current = [], []
        for piece in units(text, self.max_tokens):
            if current and count_tokens(_join(current + [piece])) > self.max_tokens:
                chunks.append(_join(current))
                current = []
            current.append(piece)
        if current:
            chunks.append(_join(current))
        return chunks


class SlidingWindowChunker:
    """Like TokenChunker, but each chunk repeats the end of the one before it."""

    def __init__(self, max_tokens: int = 200, overlap_tokens: int = 50):
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

    def split(self, text: str) -> list[str]:
        chunks, current = [], []
        for piece in units(text, self.max_tokens):
            if current and count_tokens(_join(current + [piece])) > self.max_tokens:
                chunks.append(_join(current))
                # carry over the last few pieces, up to overlap_tokens
                tail = []
                for unit in reversed(current):
                    if count_tokens(_join([unit] + tail)) > self.overlap_tokens:
                        break
                    tail.insert(0, unit)
                current = tail if count_tokens(_join(tail + [piece])) <= self.max_tokens else []
            current.append(piece)
        if current:
            chunks.append(_join(current))
        return chunks


class SemanticChunker:
    """Starts a new chunk where the topic changes.

    Neighbouring pieces with low similarity (bottom `percentile` on the page) mark a
    topic change. Chunks are at least min_tokens and at most max_tokens.
    """

    def __init__(self, max_tokens: int = 200, percentile: float = 25, min_tokens: int = 50):
        self.max_tokens = max_tokens
        self.percentile = percentile
        self.min_tokens = min_tokens

    def split(self, text: str) -> list[str]:
        import numpy as np

        from kb.embed import get_model  # imported here because kb.embed imports this file

        pieces = units(text, self.max_tokens)
        if len(pieces) < 2:
            return pieces
        vectors = get_model().encode(pieces, normalize_embeddings=True)
        similarity = (vectors[:-1] * vectors[1:]).sum(axis=1)  # piece i vs piece i + 1
        cutoff = np.percentile(similarity, self.percentile)

        chunks, current = [], [pieces[0]]
        for i, piece in enumerate(pieces[1:], start=1):
            topic_change = similarity[i - 1] < cutoff and count_tokens(_join(current)) >= self.min_tokens
            too_big = count_tokens(_join(current + [piece])) > self.max_tokens
            if topic_change or too_big:
                chunks.append(_join(current))
                current = []
            current.append(piece)
        chunks.append(_join(current))
        return chunks


CHUNKERS = {"token": TokenChunker, "sliding": SlidingWindowChunker, "semantic": SemanticChunker}
# best recall and fewest tokens on the test questions, see kb.evaluate
DEFAULT_STRATEGY = "semantic"


def chunk_pages(pages, chunker: Chunker) -> list[Chunk]:
    chunks = []
    for page in pages:
        for number, text in enumerate(chunker.split(page.text), start=1):
            chunks.append(
                Chunk(
                    id=f"{page.name}#{number}",
                    page=page.name,
                    page_sha256=page.sha256,
                    text=text,
                    tokens=count_tokens(text),
                )
            )
    return chunks


if __name__ == "__main__":
    pages = load_corpus()
    for name, chunker in CHUNKERS.items():
        chunks = chunk_pages(pages, chunker())
        sizes = [chunk.tokens for chunk in chunks]
        print(
            f"{name:<9} {len(chunks):3d} chunks, tokens per chunk: "
            f"min {min(sizes)}, max {max(sizes)}, average {sum(sizes) // len(sizes)}, total {sum(sizes)}"
        )

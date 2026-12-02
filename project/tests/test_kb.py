"""Knowledge-base checks that need neither the embedding model nor the server's index."""

import hashlib
import json
import runpy
import sys
import time
import warnings

import pytest

from kb import embed, evaluate, load, retrieve
from kb.chunk import CHUNKERS, DEFAULT_STRATEGY, blocks, count_tokens, units
from kb.evaluate import check_cases


def test_every_eval_phrase_is_on_its_page():
    check_cases()  # raises if a page was edited and a label no longer matches


def test_default_strategy_exists():
    assert DEFAULT_STRATEGY in CHUNKERS


LONG_CODE = "def summarize(items):\n" + "".join(
    f"    total_{i} = compute_value(item_{i}, weight_{i})\n" for i in range(60)) + "\n    return total_0\n"


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_a_code_block_longer_than_a_chunk_is_split_between_lines(fence):
    # it was one piece however long. Each piece has the block's fences, so it's a code block too
    code = f"{fence}python\n{LONG_CODE}{fence}"
    page = f"# Totals\n\nHow the totals are computed:\n\n{code}\n\nThat is all."
    first, *pieces, last = units(page, max_tokens=200)
    assert (first, last) == ("# Totals\n\nHow the totals are computed:", "That is all.")
    assert [count_tokens(piece) for piece in pieces] == [200, 48]  # the fences count too
    assert all(piece.startswith(f"{fence}python\n") and piece.endswith(f"\n{fence}") for piece in pieces)
    assert [line for piece in pieces for line in piece.split("\n")[1:-1]] == LONG_CODE.splitlines()
    # one that fits stays whole
    assert units(page, max_tokens=count_tokens(code)) == [first, code, last]


def test_a_code_line_longer_than_a_piece_is_split_on_words():
    # like a paragraph between two ~ heading underlines, which Markdown reads as code: a 453-word chunk
    words = [f"word{i}" for i in range(450)]
    pieces = units(f"Title\n~~~~~\n\n{' '.join(words)}\n\nNext\n~~~~~~", max_tokens=200)
    assert pieces == ["Title",
                      "~~~~~\n\n" + " ".join(words[:198]) + "\n~~~~~~",
                      "~~~~~\n" + " ".join(words[198:396]) + "\n~~~~~~",
                      "~~~~~\n" + " ".join(words[396:]) + "\n\nNext\n~~~~~~"]


@pytest.mark.parametrize("paragraphs", [0, 3], ids=["alone", "with text after it"])
@pytest.mark.parametrize("closing", ["", "\n```"], ids=["never closed", "closed"])
def test_an_opening_line_longer_than_a_piece_is_split_on_words(paragraphs, closing):
    # a line of text that starts with ``` is a fence, as Markdown reads it. Alone, its block was one piece
    # of any length, and with text after it, every piece was a copy of the line and a word of the text
    code = "``` " + " ".join(f"word{i}" for i in range(450)) + "".join([f"\n\n{PUSH}"] * paragraphs)
    first, *later = units(f"Intro.\n\n{code}{closing}", max_tokens=200)[1:]
    assert all(count_tokens(piece) <= 200 and piece.endswith(closing) for piece in [first, *later])
    assert all(piece.startswith("``` word0\n") for piece in later)  # only the fence and the word after it
    kept = [first] + [piece.removeprefix("``` word0\n") for piece in later]
    assert " ".join(piece.removesuffix(closing) for piece in kept).split() == code.split()


def test_later_pieces_of_a_code_block_repeat_only_its_fence_and_language():
    code = f"```python title=totals.py\n{LONG_CODE}```"
    first, second = units(code, max_tokens=200)
    assert first.startswith("```python title=totals.py\n") and second.startswith("```python\n")
    assert [line for piece in (first, second) for line in piece.split("\n")[1:-1]] == LONG_CODE.splitlines()


@pytest.mark.parametrize("outer", ["~~~", "````"])
def test_a_shorter_or_different_fence_doesnt_end_a_code_block(outer):
    example = f"{outer}markdown\nExample:\n\n```python\nx = 1\n```\n\nEnd of example.\n{outer}"
    assert blocks(f"Intro.\n\n{example}\n\nAfter the example.") == [
        ("Intro.", False), (example, True), ("After the example.", False)]


def test_a_fence_with_text_after_it_doesnt_end_a_code_block():
    # like the next block's opening fence, when this one's closing fence is missing
    code = "```python\nx = 1\n```python\ny = 2\n```"
    assert blocks(f"{code}\n\nAfter the code.") == [(code, True), ("After the code.", False)]


@pytest.mark.parametrize("first, is_code", [
    ("```python\ndef f():\n\n    return 1\n```", True),
    ("# Title", False),
], ids=["fence", "heading"])
def test_a_byte_order_mark_doesnt_hide_the_first_line(first, is_code):
    # a page from a file saved with one: the opening fence or heading on its first line was missed
    assert blocks(f"\ufeff{first}\n\nAfter it.") == [(first, is_code), ("After it.", False)]


@pytest.mark.parametrize("text, expected", [
    ("```\nx = 1\n````\n\nAfter.", [("```\nx = 1\n````", True), ("After.", False)]),
    ("~~~\nx = 1\n~~~~\n\nAfter.", [("~~~\nx = 1\n~~~~", True), ("After.", False)]),
    ("Run this:\n```bash\npip install x\n```", [("Run this:", False), ("```bash\npip install x\n```", True)]),
    ("1. Install it:\n\n    ```bash\n    pip install x\n\n    pip install y\n    ```",
     [("1. Install it:", False), ("    ```bash\n    pip install x\n\n    pip install y\n    ```", True)]),
], ids=["longer close", "longer tilde close", "right after text", "indented"])
def test_how_a_code_block_starts_and_ends(text, expected):
    assert blocks(text) == expected


def test_a_backtick_block_thats_never_closed_runs_to_the_end_of_the_page():
    # as in Markdown: a page that forgot its last closing fence had that code read as text, and a long
    # block split on words, with its line breaks lost
    assert blocks("Intro.\n\n```\nx = 1\n\ny = 2") == [("Intro.", False), ("```\nx = 1\n\ny = 2", True)]
    pieces = units(f"Intro.\n\n```python\n{LONG_CODE}", max_tokens=200)[1:]
    assert all(piece.startswith("```python\n") and count_tokens(piece) <= 200 for piece in pieces)
    assert [line for piece in pieces for line in piece.split("\n")[1:]] == LONG_CODE.splitlines()


@pytest.mark.parametrize("line", [
    "```js``` marks inline code; a fence needs its own line.",
    "``` starts a code block, and `~~~` does too.",
], ids=["inline code", "a backtick later on"])
def test_a_backtick_line_with_another_backtick_on_it_is_text(line):
    # as in Markdown, it's inline code, not a fence: the rest of the page was one code block, its headings
    # lines of code, and every piece of it started with a copy of the line
    text = f"{line}\n\n# Next\n\nSome text after it."
    assert blocks(text) == [(line, False), ("# Next", False), ("Some text after it.", False)]


def test_a_long_run_of_backticks_takes_no_longer_than_its_length():
    # a page's lines are matched against the fence pattern while the server waits: one line of a page's
    # largest size (kb.manage.MAX_PAGE_CHARS) that ran ` to near its end took about 5 s
    line = "`" * 199_998 + "x`"
    start = time.perf_counter()
    assert blocks(line) == [(line, False)]
    assert time.perf_counter() - start < 0.5


@pytest.mark.parametrize("text, expected", [
    ("Notes.\n\n~~~~~~~~~~\n\n```python\nx = 1\n\ny = 2\n```\n\n~~~\nz = 3\n\n~~~\n\nThe end.",
     [("Notes.", False), ("~~~~~~~~~~", False), ("```python\nx = 1\n\ny = 2\n```", True),
      ("~~~\nz = 3\n\n~~~", True), ("The end.", False)]),
    ("Install\n~~~~~~~\n\nRun it.\n\nUse\n~~~\n\nCall it.",
     [("Install\n~~~~~~~", False), ("Run it.", False), ("Use\n~~~", False), ("Call it.", False)]),
], ids=["separator", "underlines, the first the longest"])
def test_a_tilde_fence_thats_never_closed_is_a_line_of_text(text, expected):
    # like a lone separator line: the rest of the page was read as text, its ``` blocks too
    assert blocks(text) == expected


def test_a_long_code_block_after_a_lone_separator_keeps_its_line_breaks():
    # it was read as text, split on words onto one line and cut mid-statement
    code = f"```python\n{LONG_CODE}```"
    page = f"Intro text.\n\n{'~' * 20}\n\nMore text.\n\n{code}"
    assert blocks(page) == [("Intro text.", False), ("~" * 20, False), ("More text.", False), (code, True)]
    pieces = units(page, max_tokens=200)[3:]
    assert [line for piece in pieces for line in piece.split("\n")[1:-1]] == LONG_CODE.splitlines()


@pytest.mark.parametrize("text", [
    "Intro.\n\n~~~\nx = 1\n~~~python\n\nAfter.",
    "Notes.\n\n~~~~~~~~~~\n\n~~~~~~~~~~ Part two ~~~~~~~~~~\n\nThe end.",
], ids=["next block's fence", "decorated heading"])
def test_a_line_of_tildes_with_text_after_it_doesnt_close_a_fence(text):
    # so a fence with only such lines after it is never closed, and is a line of text
    assert blocks(text) == [(paragraph, False) for paragraph in text.split("\n\n")]


RETRIES = ("The client library retries a request when the server answers with a rate limit error, "
           "waiting a little longer each time before it gives up and reports the failure. ") * 3
PUSH = ("Push the image to the registry before you deploy, because the cluster pulls it from there "
        "and a missing tag makes every new pod fail to start until someone notices. ") * 3


def rst_page(*titles):
    """A text page with its section titles underlined with ~, as RST does."""
    sections = [f"{title}\n{'~' * len(title)}\n\n" + "\n\n".join([RETRIES] * (6 if i else 2))
                for i, title in enumerate(titles)]
    return "\n\n".join(["Client guide\n============", *sections])


def steps_page(text_after_fences):
    """A Markdown page of ~~~ blocks under a heading with a short ~ underline."""
    steps = [f"Step {n}:\n\n~~~\nrun_step --number {n} --verbose\nrun_check --number {n}\n~~~\n"
             + (f"That runs step {n}.\n" if text_after_fences else "") + "\n" + "\n\n".join([RETRIES] * 3) + "\n"
             for n in range(1, 6)]
    return "API\n~~~\n\nIntro text for the page.\n\n" + "\n".join(steps)


AFTER_EXAMPLE = "\n\n" + "\n\n".join([PUSH] * 6) + "\n\nA whole example:\n~~~\n```python\nprint(1)\n```\n~~~\n"


@pytest.mark.parametrize("page", [
    rst_page("Usage", "Installation", "Retries", "Logging"),
    rst_page("Installation", "Usage", "Retries", "Configuration"),
    # these broke rules that tell ~ underlines from ~~~ fences by the lines around them
    steps_page(text_after_fences=False),
    steps_page(text_after_fences=True),
    "To start a code block, type three backticks and the language:\n~~~\n\n```python\n~~~" + AFTER_EXAMPLE,
    "Or:\n~~~\n```python\n~~~" + AFTER_EXAMPLE,
    "# Deploying\n\nBuild the image:\n~~~\n\ndocker build -t app .\n~~~\nThen push it.\n\n"
    + "\n\n".join([PUSH] * 6) + "\n\nRun it:\n~~~\ndocker run app\n~~~\n",
    # a line of text that starts with ```: inline code, or a long opening line
    "```fetch()``` returns a promise " + " ".join(["word"] * 250) + "\n\n" + "\n\n".join([PUSH] * 10),
    "``` " + " ".join(["word"] * 230) + "\n\n" + "\n\n".join([PUSH] * 3),
], ids=["rst, a later underline longer", "rst, the last underline longest", "steps", "steps, text after fences",
        "fence example, blank line", "fence example", "deploying", "inline code", "long opening line"])
@pytest.mark.parametrize("strategy", list(CHUNKERS))
def test_no_chunk_is_over_max_tokens_whatever_the_fence_lines_mean(strategy, page, fake_model):
    # Markdown reads two lines of ~ as a code block's fences, heading underlines too, and code blocks
    # weren't split: whole sections were one chunk of 525 or 1225 words. Then every piece of a split
    # block repeated its whole opening line, even a long line of text: chunks of 232 or 255 words
    assert max(count_tokens(chunk) for chunk in CHUNKERS[strategy](max_tokens=200).split(page)) <= 200


OUTLINE = "\n\n".join(f"## Section {n}: deploying service {n} to the cluster" for n in range(300))
LONG_HEADING = "# " + " ".join(f"word{i}" for i in range(1000))
HEADINGS = "#\n\n" * 66_666  # a page of headings of kb.manage.MAX_PAGE_CHARS
HEADINGS_THEN_CODE = ("\n\n".join(f"## Step {n}" for n in range(150)) + "\n\n```python\n"
                      + "".join(f"value_{i} = compute(item_{i})\n" for i in range(400)) + "```")


@pytest.mark.parametrize("page, sizes", [
    (OUTLINE, [45] * 60),  # 5 headings a piece
    (LONG_HEADING, [200] * 5 + [1]),  # text
    (HEADINGS_THEN_CODE, [48] * 9 + [18 + 200] + [200] * 5 + [14]),  # the last 6 headings go with the code
], ids=["outline", "long heading line", "headings then code"])
def test_a_run_of_headings_is_at_most_a_quarter_of_max_tokens(page, sizes):
    # a run of headings was one piece however long, put in front of the block after it, and a line that
    # starts with # was a heading however long
    assert [count_tokens(piece) for piece in units(page, max_tokens=200)] == sizes


@pytest.mark.parametrize("max_tokens, words, sizes", [
    (200, 50, [50 + 200]),  # a heading, in front of the paragraph
    (200, 51, [51, 200]),  # text
    (200, 199, [199, 200]),
    (100, 25, [25 + 100]),
    (100, 26, [26, 100]),
], ids=["a quarter", "longer", "nearly a chunk", "a quarter at 100", "longer at 100"])
def test_a_line_starting_with_a_hash_is_a_heading_up_to_a_quarter_of_max_tokens(max_tokens, words, sizes):
    # a longer line starting with # was a heading too, put in front of the paragraph after it: one of 199
    # words made a 399-word piece. With headings of up to a quarter, a piece is at most 250 words at 200
    line = "# " + " ".join(f"title{i}" for i in range(words - 1))
    paragraph = " ".join(f"text{i}" for i in range(max_tokens))
    assert [count_tokens(piece) for piece in units(f"{line}\n\n{paragraph}", max_tokens=max_tokens)] == sizes


def test_a_page_of_headings_takes_no_longer_than_its_length():
    # it was one piece of 66,666 words, and each heading copied the run before it
    start = time.perf_counter()
    pieces = units(HEADINGS, max_tokens=200)
    assert time.perf_counter() - start < 0.5
    assert [count_tokens(piece) for piece in pieces] == [50] * 1333 + [16]


def kept_words(chunks, overlap):
    """The chunks' words, without the fences each piece of a long code block repeats, or the paragraphs a
    chunk starts with that end the chunk before it, up to overlap words of them (the sliding chunker's)."""
    words, before = [], ""
    for chunk in chunks:
        paragraphs, repeated = chunk.split("\n\n"), 0
        for n in range(1, len(paragraphs)):
            start = "\n\n".join(paragraphs[:n])
            if count_tokens(start) > overlap:
                break
            if f"\n\n{before}".endswith(f"\n\n{start}"):
                repeated = n
        words += [word for word in "\n\n".join(paragraphs[repeated:]).split() if not word.startswith("```")]
        before = chunk
    return words


@pytest.mark.parametrize("page", [OUTLINE, LONG_HEADING, HEADINGS, HEADINGS_THEN_CODE],
                         ids=["outline", "long heading line", "page of headings", "headings then code"])
@pytest.mark.parametrize("strategy", list(CHUNKERS))
def test_headings_add_at_most_a_quarter_of_max_tokens_to_a_chunk(strategy, page, fake_model):
    # /kb/search returned chunks of 2700, 1001, 66,666 and 650 words, and /ask put them in the prompt whole
    chunks = CHUNKERS[strategy](max_tokens=200).split(page)
    assert max(count_tokens(chunk) for chunk in chunks) <= 200 + 50
    expected = [word for word in page.split() if not word.startswith("```")]
    assert kept_words(chunks, overlap=50 if strategy == "sliding" else 0) == expected


def test_the_shipped_pages_chunk_as_when_kb_evaluate_measured_them():
    # the README's kb.evaluate numbers are for these chunks, at the default max_tokens of 200, and an index
    # built before a change to chunk.py keeps its chunks, as kb_version only changes with the pages. The
    # semantic chunker groups the same units, so its chunks only move when they do. A change that moves them
    # needs kb.evaluate run again for the README, and a new digest here
    pages = load.load_corpus([load.CORPUS_DIR, load.CORPUS_DIR.parent / "zorbit" / "corpus"])
    chunked = [[units(page.text, 200), CHUNKERS["token"]().split(page.text), CHUNKERS["sliding"]().split(page.text)]
               for page in pages]
    assert len(pages) == 18
    digest = hashlib.sha256(json.dumps(chunked).encode()).hexdigest()
    assert digest == "8736cb6ac209a003d2fe235004714bdf5c2e3ef89fc5dcf1b690af4a4c7d7633"


@pytest.fixture
def fake_model(monkeypatch):
    """A fake embedding model, so nothing loads the real one."""
    from tests.test_kb_manage import FakeModel

    monkeypatch.setattr(embed, "get_model", FakeModel)
    monkeypatch.setattr(retrieve, "get_model", FakeModel)


@pytest.fixture
def kb_folders(monkeypatch, tmp_path, fake_model):
    """Empty base and user page folders, the server's index folder, and a fake embedding model."""
    base, user, server = tmp_path / "corpus", tmp_path / "user_corpus", tmp_path / "index"
    base.mkdir()
    user.mkdir()
    monkeypatch.setattr(load, "CORPUS_DIR", base)
    monkeypatch.setattr(load, "USER_CORPUS_DIR", user)
    monkeypatch.setattr(embed, "INDEX_DIR", server)
    monkeypatch.setattr(retrieve, "INDEX_DIR", server)
    monkeypatch.setattr(retrieve, "_indexes", {})
    return base, user, server


ONE_CASE = [("Where do query parameters go?", "builtin.md", "question mark")]


def test_the_scores_are_for_the_base_pages_only(kb_folders):
    # the server's index has the pages added through /kb too, and they compete with the answers
    base, user, server = kb_folders
    (base / "builtin.md").write_text("# Built in\n\nQuery parameters come after the question mark.", encoding="utf-8")
    (user / "mine.md").write_text("Where do query parameters go?", encoding="utf-8")
    embed.build_index("token", server)  # as the /kb rebuild does
    built = (server / "token" / "index.json").read_text(encoding="utf-8")

    assert evaluate.evaluate("token", k=1, cases=ONE_CASE)["recall"] == 1
    assert (server / "token" / "index.json").read_text(encoding="utf-8") == built  # left as it is


def test_the_scores_are_for_the_pages_as_they_are_now(kb_folders):
    # an index built before a page changed has its old text
    base, _, server = kb_folders
    page = base / "builtin.md"
    page.write_text("# Built in\n\nQuery parameters come after the ?.", encoding="utf-8")
    embed.build_index("token", server)
    page.write_text("# Built in\n\nQuery parameters come after the question mark.", encoding="utf-8")

    assert evaluate.evaluate("token", k=1, cases=ONE_CASE)["recall"] == 1


def test_a_phrase_only_on_a_user_page_isnt_on_its_page(kb_folders):
    # a user page with a base page's name isn't what's scored
    base, user, _ = kb_folders
    (base / "builtin.md").write_text("Query parameters come after the ?.", encoding="utf-8")
    (user / "builtin.md").write_text("Query parameters come after the question mark.", encoding="utf-8")

    with pytest.raises(ValueError, match="question mark"):
        check_cases(ONE_CASE)


def run_command(monkeypatch, module, *arguments):
    """Run `python -m module arguments` in this process."""
    monkeypatch.setattr(sys, "argv", [module, *arguments])
    with warnings.catch_warnings():
        # runpy warns that the module was imported already, which doesn't matter here
        warnings.filterwarnings("ignore", ".*found in sys.modules", RuntimeWarning)
        runpy.run_module(module, run_name="__main__")


@pytest.fixture
def two_page_index(kb_folders):
    """The server's token index of two pages, a chunk each."""
    base, _, server = kb_folders
    (base / "builtin.md").write_text("# Built in\n\nQuery parameters come after the question mark.", encoding="utf-8")
    (base / "other.md").write_text("# Other\n\nZebras have stripes.", encoding="utf-8")
    embed.build_index("token", server)


@pytest.mark.parametrize("k", [1, 2])
def test_retrieve_from_the_command_line_shows_the_top_k_chunks(k, two_page_index, monkeypatch, capsys):
    run_command(monkeypatch, "kb.retrieve", "--strategy", "token", "-k", str(k), "where do query parameters go?")
    assert capsys.readouterr().out.count(".md#1  (") == k


@pytest.mark.parametrize("k", ["0", "-1"])
def test_retrieve_from_the_command_line_needs_k_of_at_least_1(k, two_page_index, monkeypatch, capsys):
    # -k 0 showed no chunks, and -1 every chunk but the worst match
    with pytest.raises(SystemExit) as stopped:
        run_command(monkeypatch, "kb.retrieve", "--strategy", "token", "-k", k, "where do query parameters go?")
    out, err = capsys.readouterr()
    assert (stopped.value.code, out) == (2, "")
    assert "-k must be at least 1" in err


@pytest.mark.parametrize("arguments, k", [((), 3), (("-k", "1"), 1)], ids=["no -k", "-k 1"])
def test_evaluate_from_the_command_line_scores_each_strategy(arguments, k, fake_model, monkeypatch, capsys):
    run_command(monkeypatch, "kb.evaluate", *arguments)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"{len(evaluate.CASES)} questions, top {k} chunks"
    assert lines[2].split()[:2] == ["strategy", f"recall@{k}"]
    assert [line.split()[0] for line in lines[3:]] == list(CHUNKERS)


@pytest.mark.parametrize("k", ["0", "-1"])
def test_evaluate_from_the_command_line_needs_k_of_at_least_1(k, fake_model, monkeypatch, capsys):
    # -k 0 scored every strategy 0%, and -1 counted every chunk but the worst match:
    # a recall@-1 of 100% for every strategy
    with pytest.raises(SystemExit) as stopped:
        run_command(monkeypatch, "kb.evaluate", "-k", k)
    out, err = capsys.readouterr()
    assert (stopped.value.code, out) == (2, "")
    assert "-k must be at least 1" in err

"""Knowledge-base checks that need neither the embedding model nor the server's index."""

import runpy
import sys
import warnings

import pytest

from kb import embed, evaluate, load, retrieve
from kb.chunk import CHUNKERS, DEFAULT_STRATEGY, blocks, units
from kb.evaluate import check_cases


def test_every_eval_phrase_is_on_its_page():
    check_cases()  # raises if a page was edited and a label no longer matches


def test_default_strategy_exists():
    assert DEFAULT_STRATEGY in CHUNKERS


LONG_CODE = "def summarize(items):\n" + "".join(
    f"    total_{i} = compute_value(item_{i}, weight_{i})\n" for i in range(60)) + "\n    return total_0\n"


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_a_long_code_block_stays_whole_with_its_lines(fence):
    # a ~~~ block was read as prose: split at its blank lines, and on words with its line breaks lost
    code = f"{fence}python\n{LONG_CODE}{fence}"
    page = f"# Totals\n\nHow the totals are computed:\n\n{code}\n\nThat is all."
    assert units(page, max_tokens=200) == ["# Totals\n\nHow the totals are computed:", code, "That is all."]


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


@pytest.mark.parametrize("text, expected", [
    ("Intro.\n\n```\nx = 1\n\ny = 2", [("Intro.", False), ("```\nx = 1", False), ("y = 2", False)]),
    ("Install\n~~~~~~~\n\nRun it.\n\nUse\n~~~\n\nCall it.",
     [("Install\n~~~~~~~", False), ("Run it.", False), ("Use\n~~~", False), ("Call it.", False)]),
], ids=["backticks", "underlines"])
def test_a_fence_thats_never_closed_doesnt_start_a_code_block(text, expected):
    # like the ~ underlines of a text page, the first one the longest: the rest of the page was one
    # code block, and code blocks are never split, however long
    assert blocks(text) == expected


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

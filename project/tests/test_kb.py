"""Knowledge-base checks that don't need the embedding model or a built index."""

import pytest

from kb import embed, evaluate, load, retrieve
from kb.chunk import CHUNKERS, DEFAULT_STRATEGY
from kb.evaluate import check_cases


def test_every_eval_phrase_is_on_its_page():
    check_cases()  # raises if a page was edited and a label no longer matches


def test_default_strategy_exists():
    assert DEFAULT_STRATEGY in CHUNKERS


@pytest.fixture
def kb_folders(monkeypatch, tmp_path):
    """Empty base and user page folders, the server's index folder, and a fake embedding model."""
    from tests.test_kb_manage import FakeModel

    base, user, server = tmp_path / "corpus", tmp_path / "user_corpus", tmp_path / "index"
    base.mkdir()
    user.mkdir()
    monkeypatch.setattr(load, "CORPUS_DIR", base)
    monkeypatch.setattr(load, "USER_CORPUS_DIR", user)
    monkeypatch.setattr(embed, "INDEX_DIR", server)
    monkeypatch.setattr(retrieve, "INDEX_DIR", server)
    monkeypatch.setattr(retrieve, "_indexes", {})
    monkeypatch.setattr(embed, "get_model", FakeModel)
    monkeypatch.setattr(retrieve, "get_model", FakeModel)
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

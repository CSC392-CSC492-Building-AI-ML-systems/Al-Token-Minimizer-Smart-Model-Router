"""The knowledge hub: adding/removing pages, the rebuild, and the /kb endpoints.

The embedding model is replaced by a tiny bag-of-words fake and every folder is
temporary, so nothing is downloaded and the real corpus and index are untouched.

Run from the project folder:
    uv run --with pytest pytest tests/test_kb_manage.py -v
"""

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
from filelock import FileLock

os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")  # main.py needs one at import

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from kb import chunk, embed, load, manage, retrieve  # noqa: E402

real_get_model = embed.get_model  # kb_dirs swaps in FakeModel


class FakeModel:
    """Each word adds 1 to one of 64 slots, so texts sharing words are close."""

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture(autouse=True)
def kb_dirs(monkeypatch, tmp_path):
    base, user, index = tmp_path / "corpus", tmp_path / "user_corpus", tmp_path / "index"
    base.mkdir()
    (base / "builtin.md").write_text("# Built in\n\nQuery parameters come after the question mark.", encoding="utf-8")
    monkeypatch.setattr(load, "CORPUS_DIR", base)
    monkeypatch.setattr(load, "USER_CORPUS_DIR", user)
    monkeypatch.setattr(embed, "INDEX_DIR", index)
    monkeypatch.setattr(retrieve, "INDEX_DIR", index)
    monkeypatch.setattr(retrieve, "_indexes", {})
    monkeypatch.setattr(embed, "get_model", FakeModel)
    monkeypatch.setattr(retrieve, "get_model", FakeModel)
    monkeypatch.setattr(chunk, "DEFAULT_STRATEGY", "token")  # the semantic chunker would import the real model
    monkeypatch.setattr(manage, "DEFAULT_STRATEGY", "token")
    monkeypatch.setattr(main, "DEFAULT_KB_STRATEGY", "token")
    monkeypatch.setattr(manage, "_status", {"state": "ready", "pending": 0, "error": None,
                                            "built_at": None, "seconds": None})
    return base, user, index


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


# ------------------------------------------------------------------ page names


@pytest.mark.parametrize("raw, expected", [
    ("Course Notes", "course-notes.md"),
    ("notes.txt", "notes.md"),
    ("NOTES.MD", "notes.md"),
    ("../../main.py", "main.py.md"),
    ("..\\..\\secrets", "secrets.md"),
    ("  a/b/c.markdown ", "c.md"),
])
def test_clean_name_stays_inside_the_folder(raw, expected):
    assert manage.clean_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "...", "///", "#$%"])
def test_clean_name_rejects_names_without_letters(raw):
    with pytest.raises(manage.PageError):
        manage.clean_name(raw)


# ------------------------------------------------------------------ add / delete


def test_add_page_saves_to_the_user_folder(kb_dirs):
    _, user, _ = kb_dirs
    assert manage.add_page("My Notes", "# Notes\n\nhello") == {"name": "my-notes.md", "replaced": False}
    assert (user / "my-notes.md").read_text(encoding="utf-8") == "# Notes\n\nhello"
    assert manage.add_page("my-notes", "new text")["replaced"] is True
    assert not list(user.glob("*.tmp"))


def test_two_saves_of_one_page_at_the_same_time_both_work(kb_dirs, monkeypatch):
    """A double submit, two tabs or two workers can save the same name at once.
    Here both have written their text before either moves it into place."""
    _, user, _ = kb_dirs
    both_written = threading.Barrier(2, timeout=10)
    real_replace = os.replace

    def replace_once_both_wrote(src, dst):
        both_written.wait()
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace_once_both_wrote)
    texts = {"a": "text from A " * 1000, "b": "text from B"}
    errors = []

    def save(text):
        try:
            manage.add_page("notes", text)
        except Exception as exc:  # e.g. FileNotFoundError, which /kb/pages answers with a 500
            errors.append(exc)

    threads = [threading.Thread(target=save, args=(text,)) for text in texts.values()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert errors == []
    assert (user / "notes.md").read_text(encoding="utf-8") in texts.values()
    assert not list(user.glob("*.tmp"))


def test_a_page_saved_while_another_save_writes_counts_as_replaced(kb_dirs, monkeypatch):
    """`replaced` says whether the save replaced a page, also one saved while it was writing."""
    _, user, _ = kb_dirs
    real_write_text = Path.write_text

    def other_save_lands_meanwhile(self, *args, **kwargs):
        written = real_write_text(self, *args, **kwargs)
        if self.suffix == ".tmp":
            real_write_text(user / "notes.md", "saved by another request", encoding="utf-8")
        return written

    monkeypatch.setattr(Path, "write_text", other_save_lands_meanwhile)
    assert manage.add_page("notes", "mine")["replaced"] is True
    assert (user / "notes.md").read_text(encoding="utf-8") == "mine"


def test_list_pages_marks_where_pages_come_from():
    manage.add_page("extra", "text")
    sources = {page["name"]: page["source"] for page in manage.list_pages()}
    assert sources == {"builtin.md": "base", "extra.md": "user"}


def test_a_page_deleted_while_the_folder_is_read_is_left_out(monkeypatch):
    """DELETE /kb/pages can remove a page between listing the folder and reading the page."""
    manage.add_page("gone", "text")
    read_text = Path.read_text

    def deleted_just_before(self, *args, **kwargs):
        if self.name == "gone.md":
            self.unlink()
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deleted_just_before)
    assert [page["name"] for page in manage.list_pages()] == ["builtin.md"]


@pytest.mark.parametrize("name, text, message", [
    ("builtin", "text", "built-in page"),
    ("empty", "   \n", "empty"),
    ("big", "x" * (manage.MAX_PAGE_CHARS + 1), "over"),
], ids=["builtin-name", "empty", "too-big"])  # short ids: Windows caps the env var pytest puts them in
def test_add_page_rejects(name, text, message):
    with pytest.raises(manage.PageError, match=message):
        manage.add_page(name, text)


def test_delete_page_removes_only_user_pages(kb_dirs):
    base, user, _ = kb_dirs
    manage.add_page("extra", "text")
    assert manage.delete_page("extra.md") == "extra.md"
    assert not (user / "extra.md").exists()
    with pytest.raises(FileNotFoundError):
        manage.delete_page("builtin.md")  # looked up in the user folder only
    assert (base / "builtin.md").exists()
    with pytest.raises(manage.PageError):
        manage.delete_page("../builtin.md")


# ------------------------------------------------------------------ rebuild


def test_rebuild_swaps_in_an_index_with_the_new_page():
    manage.add_page("zebras", "Zebras have black and white stripes.")
    manage.mark_pending()
    assert manage.status()["state"] == "rebuilding"
    manage.rebuild()
    current = manage.status()
    assert current["state"] == "ready" and current["up_to_date"] and current["chunks"] == 2
    hits = retrieve.retrieve("zebras stripes", k=1, strategy="token")
    assert hits[0]["page"] == "zebras.md"


def test_failed_rebuild_reports_an_error(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("private detail")

    monkeypatch.setattr(embed, "build_index", broken)
    manage.mark_pending()
    manage.rebuild()
    current = manage.status()
    assert current["state"] == "error" and current["error"] == "RuntimeError"


def test_changes_during_a_rebuild_share_one_rebuild(monkeypatch):
    """A burst of page changes must not queue a rebuild (and a server thread) each."""
    started, release, builds = threading.Event(), threading.Event(), []

    def slow_build(strategy, index_dir):
        builds.append(strategy)
        started.set()
        assert release.wait(10)
        return {"kb_version": "v", "chunks": []}, np.zeros((0, 64), dtype=np.float32)

    monkeypatch.setattr(embed, "build_index", slow_build)
    monkeypatch.setattr(manage, "_waiting", False)

    def schedule():
        manage.mark_pending()
        thread = threading.Thread(target=manage.rebuild, daemon=True)
        thread.start()
        return thread

    first = schedule()
    assert started.wait(10)  # the first rebuild is now embedding
    later = [schedule() for _ in range(5)]  # five more changes arrive meanwhile
    deadline = time.monotonic() + 10
    while sum(thread.is_alive() for thread in later) > 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    try:
        # one of them waits its turn, the other four leave their change to it
        assert sum(thread.is_alive() for thread in later) == 1
        assert builds == ["token"]
        assert manage.status()["state"] == "rebuilding"
    finally:
        release.set()
        for thread in [first, *later]:
            thread.join(10)
    assert builds == ["token", "token"]
    assert manage.status()["state"] == "ready"


def test_a_build_waits_for_another_workers_build_then_reads_the_pages(kb_dirs):
    """Another process (a server worker, python -m kb.embed) is building the index. A
    build that waits for it must read the pages after that, or it saves older pages
    over the newer index."""
    _, _, index = kb_dirs
    (index / "token").mkdir(parents=True)
    hold = ("import sys; from filelock import FileLock; lock = FileLock(sys.argv[1]); lock.acquire(); "
            "print('held', flush=True); sys.stdin.read()")
    with subprocess.Popen([sys.executable, "-c", hold, str(index / "token" / "build.lock")],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as other:
        assert other.stdout.readline() == "held\n"
        build = threading.Thread(target=embed.build_index, args=("token", index))
        build.start()
        build.join(0.5)
        assert build.is_alive()  # waits its turn
        manage.add_page("zebras", "Zebras have black and white stripes.")  # saved while it waits
    build.join(10)  # the other process has ended, and its lock with it
    meta, _ = retrieve.load_index("token")
    assert meta["kb_version"] == load.kb_version(load.load_corpus())


def test_builds_of_one_index_at_the_same_time_take_turns(kb_dirs, monkeypatch):
    """Two server workers, or python -m kb.embed during a /kb rebuild, can build the
    same index at once. Here the second starts while the first is saving its files."""
    _, _, index = kb_dirs
    first_saving, second_saving = threading.Event(), threading.Event()
    real_replace = os.replace

    def replace(src, dst):
        name = threading.current_thread().name
        if name == "first" and not first_saving.is_set():
            first_saving.set()
            second_saving.wait(1)  # a second build that waits its turn never gets here meanwhile
        elif name == "second":
            second_saving.set()
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    errors = []

    def build():
        try:
            embed.build_index("token", index)
        except Exception as exc:  # e.g. FileNotFoundError: the other build moved its temporary files
            errors.append(exc)

    first = threading.Thread(target=build, name="first")
    first.start()
    assert first_saving.wait(10)
    manage.add_page("zebras", "Zebras have black and white stripes.")  # only the second build can have it
    second = threading.Thread(target=build, name="second")
    second.start()
    for thread in (first, second):
        thread.join(10)

    assert errors == []
    meta, vectors = retrieve.load_index("token")
    assert meta["kb_version"] == load.kb_version(load.load_corpus())
    # both files come from the same build
    np.testing.assert_allclose(vectors, FakeModel().encode([chunk["text"] for chunk in meta["chunks"]]))
    assert not list((index / "token").glob("*.tmp"))


def test_an_index_rebuilt_by_another_worker_is_used(kb_dirs):
    """With several server workers, only the one that handles a change rebuilds the
    index. The others must use the new index too, and stop using a deleted page."""
    _, _, index = kb_dirs
    embed.build_index("token", index)
    assert manage.status()["chunks"] == 1  # this worker has loaded the index

    manage.add_page("zebras", "Zebras have black and white stripes.")
    embed.build_index("token", index)  # what another worker's rebuild does
    current = manage.status()
    assert current["up_to_date"] and current["chunks"] == 2
    assert retrieve.retrieve("zebras stripes", k=1, strategy="token")[0]["page"] == "zebras.md"

    manage.delete_page("zebras.md")
    embed.build_index("token", index)
    current = manage.status()
    assert current["up_to_date"] and current["chunks"] == 1
    assert [hit["page"] for hit in retrieve.retrieve("zebras stripes", k=3, strategy="token")] == ["builtin.md"]


LOCK_CHECKS = {"flock": embed.fcntl, "no-fcntl": None}  # how building() checks a lock; None as on Windows


@pytest.mark.parametrize("check", LOCK_CHECKS)
def test_status_says_rebuilding_while_another_worker_builds(kb_dirs, monkeypatch, check):
    _, _, index = kb_dirs
    monkeypatch.setattr(embed, "fcntl", LOCK_CHECKS[check])
    embed.build_index("token", index)
    with FileLock(index / "token" / "build.lock"):  # held by another worker's build
        assert manage.status()["state"] == "rebuilding"
    assert manage.status()["state"] == "ready"


def test_status_checks_at_the_same_time_dont_look_like_a_build(kb_dirs, monkeypatch):
    """GET /kb/status and /kb/pages run in parallel threads and workers, and each checks
    the build locks. Here two checks hold a lock at the same time, with no build."""
    fcntl = pytest.importorskip("fcntl")
    _, _, index = kb_dirs
    embed.build_index("token", index)
    both_hold_it = threading.Barrier(2, timeout=5)
    real_flock, held_together = fcntl.flock, []

    def flock(fd, operation):
        real_flock(fd, operation)
        if operation != fcntl.LOCK_UN and threading.current_thread().name == "check":
            try:
                both_hold_it.wait()
                held_together.append(fd)
            except threading.BrokenBarrierError:  # the other check couldn't take it
                pass

    monkeypatch.setattr(fcntl, "flock", flock)
    results = []
    threads = [threading.Thread(target=lambda: results.append(embed.building(index)), name="check")
               for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert results == [False, False]
    assert len(held_together) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="about Unix file modes")
@pytest.mark.parametrize("check", LOCK_CHECKS)
def test_a_build_lock_the_server_cant_write_is_checked_too(kb_dirs, monkeypatch, check):
    """An index built by another account (e.g. with sudo) leaves a build.lock this
    server can only read."""
    _, _, index = kb_dirs
    monkeypatch.setattr(embed, "fcntl", LOCK_CHECKS[check])
    embed.build_index("token", index)
    lock = index / "token" / "build.lock"
    with FileLock(lock):  # that account's build
        lock.chmod(0o444)
        during = manage.status()["state"]
    assert manage.status()["state"] == "ready"
    if check == "flock":  # needs only read access, so it sees that build too
        assert during == "rebuilding"


def test_index_files_that_dont_match_are_rejected(kb_dirs):
    _, _, index = kb_dirs
    embed.build_index("token", index)
    np.save(index / "token" / "index.npy", np.zeros((5, 64), dtype=np.float32))
    with pytest.raises(RuntimeError, match="don't match"):
        retrieve.load_index("token")


def _cut_in_half(path):
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])


DAMAGE = {
    "half-json": lambda folder: _cut_in_half(folder / "index.json"),
    "half-npy": lambda folder: _cut_in_half(folder / "index.npy"),
    "empty-npy": lambda folder: (folder / "index.npy").write_bytes(b""),
    "rows-differ": lambda folder: np.save(folder / "index.npy", np.zeros((5, 64), dtype=np.float32)),
}


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_damaged_index_is_reported_and_can_be_rebuilt(kb_dirs, client, damage):
    """A build stopped between its two renames, or a damaged file, leaves an index that
    can't be used. The status must still say so, as the UI shows Rebuild index with it."""
    _, _, index = kb_dirs
    embed.build_index("token", index)
    DAMAGE[damage](index / "token")

    status, pages = client.get("/kb/status"), client.get("/kb/pages")
    assert status.status_code == pages.status_code == 200
    for current in (status.json(), pages.json()["status"]):
        assert current["index_version"] is None and current["chunks"] == 0 and not current["up_to_date"]
    assert client.get("/kb/search", params={"q": "anything"}).status_code == 409  # as without an index
    with pytest.raises(retrieve.DamagedIndexError, match="rebuild it"):
        retrieve.load_index("token")

    assert client.post("/kb/rebuild").status_code == 202
    assert client.get("/kb/status").json()["up_to_date"]


# ------------------------------------------------------------------ the model


def test_requests_that_load_the_model_at_the_same_time_share_it(monkeypatch):
    """KB requests right after the server starts run in parallel threads, and must
    not load an embedding model each."""
    loads = []

    class SlowModel:
        def __init__(self, name):
            loads.append(name)
            time.sleep(0.2)  # the real one takes a few seconds

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = SlowModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    monkeypatch.setattr(embed, "_model", None)
    together = threading.Barrier(8, timeout=10)
    models = []

    def first_kb_request():
        together.wait()
        models.append(real_get_model())

    threads = [threading.Thread(target=first_kb_request) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert loads == [embed.EMBEDDING_MODEL]
    assert len(models) == 8 and all(model is models[0] for model in models)


# ------------------------------------------------------------------ HTTP


def test_add_list_search_and_delete_over_http(client):
    response = client.post("/kb/pages", json={"name": "Zebras", "text": "Zebras have black and white stripes."})
    assert response.status_code == 201 and response.json()["name"] == "zebras.md"

    # TestClient runs the background rebuild before returning
    listing = client.get("/kb/pages").json()
    assert {"name": "zebras.md", "source": "user"}.items() <= next(
        p for p in listing["pages"] if p["name"] == "zebras.md").items()
    assert listing["status"]["state"] == "ready" and listing["status"]["up_to_date"]

    hits = client.get("/kb/search", params={"q": "zebra stripes", "k": 1}).json()["hits"]
    assert hits[0]["page"] == "zebras.md"

    assert client.delete("/kb/pages/zebras.md").status_code == 200
    assert client.delete("/kb/pages/zebras.md").status_code == 404
    hits = client.get("/kb/search", params={"q": "zebra stripes", "k": 1}).json()["hits"]
    assert hits[0]["page"] == "builtin.md"


def test_http_errors(client):
    assert client.post("/kb/pages", json={"name": "builtin", "text": "x"}).status_code == 400
    assert client.post("/kb/pages", json={"name": "a", "text": ""}).status_code == 400
    assert client.post("/kb/pages", json={"name": "a"}).status_code == 422
    assert client.delete("/kb/pages/builtin.md").status_code == 404


@pytest.mark.parametrize("page", [{"name": "notes", "text": "caf\udce9"}, {"name": "caf\udce9", "text": "menu"}])
def test_a_page_that_isnt_unicode_is_refused(kb_dirs, client, page):
    _, user, _ = kb_dirs
    # json.dumps sends the lone surrogate as a \u escape, which is valid JSON
    response = client.post("/kb/pages", content=json.dumps(page), headers={"Content-Type": "application/json"})

    assert response.status_code == 422
    assert not user.exists() or list(user.iterdir()) == []


def test_search_without_an_index_says_so(client):
    response = client.get("/kb/search", params={"q": "anything"})
    assert response.status_code == 409


def test_manual_rebuild_builds_a_missing_index(client):
    assert client.post("/kb/rebuild").status_code == 202
    assert client.get("/kb/status").json()["chunks"] == 1

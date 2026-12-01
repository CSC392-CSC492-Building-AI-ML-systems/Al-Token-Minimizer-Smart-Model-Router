"""Check that the db client can write a row, read it back, and delete it.

Uses the real telemetry.db (created if missing) and only touches the one row it
inserts, so it's safe to run on a db that already has data.

Run from the project folder:
    uv run python -m unittest tests.db_tests -v
"""

import multiprocessing
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import db


class TestWriteReadDelete(unittest.TestCase):
    def test_write_then_check_then_delete(self):
        db.init_db()

        record = db.RequestRecord(
            endpoint="/db-test",
            model="test-model",
            prompt_hash="test-hash",
            input_tokens_raw=120,
            latency_total_ms=12.5,
            status=db.STATUS_OK,
        )
        request_id = db.insert_request(record)

        try:
            # it's in the db, with the values we wrote
            rows = db.fetch_requests(request_id=request_id)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["endpoint"], "/db-test")
            self.assertEqual(row["input_tokens_raw"], 120)
            self.assertEqual(row["latency_total_ms"], 12.5)
            self.assertEqual(row["status"], db.STATUS_OK)
            self.assertIsNone(row["output_tokens"])  # never set, so NULL
        finally:
            # always clean up, even if a check above failed
            deleted = db.delete_request(request_id)

        self.assertEqual(deleted, 1)
        self.assertEqual(db.fetch_requests(request_id=request_id), [])


class TestBadRowsAreRejected(unittest.TestCase):
    """None of these get as far as writing a row, so the real db is left as it was."""

    def setUp(self):
        db.init_db()

    def test_status_not_in_the_list(self):
        with self.assertRaises(sqlite3.IntegrityError):
            db.insert_request({"status": "great"})

    def test_status_missing(self):
        with self.assertRaises(ValueError):
            db.insert_request({"endpoint": "/db-test"})

    def test_unknown_column(self):  # e.g. the raw prompt, which is never stored
        with self.assertRaises(ValueError):
            db.insert_request({"status": db.STATUS_OK, "prompt": "hello"})


def _init_with_the_others(barrier, path, results):
    barrier.wait()
    try:
        db.init_db(path)
        results.put("ok")
    except sqlite3.OperationalError as exc:
        results.put(str(exc))


class TestSeveralProcessesStartAtOnce(unittest.TestCase):
    """uvicorn --workers runs init_db (main.py does at import) in every worker at once."""

    def start_together(self, path, processes=8):
        context = multiprocessing.get_context("spawn")
        barrier, results = context.Barrier(processes), context.Queue()
        workers = [context.Process(target=_init_with_the_others, args=(barrier, str(path), results))
                   for _ in range(processes)]
        for worker in workers:
            worker.start()
        outcomes = [results.get(timeout=60) for _ in workers]
        for worker in workers:
            worker.join()
        return outcomes

    def test_new_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.start_together(Path(tmp) / "telemetry.db"), ["ok"] * 8)

    def test_db_that_needs_new_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "telemetry.db"
            older = list(db.COLUMNS.items())[:-4]  # as made before the last four columns were added
            with closing(sqlite3.connect(path)) as conn:
                conn.execute(f"CREATE TABLE requests ({', '.join(f'{name} {kind}' for name, kind in older)})")
            self.assertEqual(self.start_together(path), ["ok"] * 8)
            self.assertEqual(db.fetch_requests(db_path=path), [])


if __name__ == "__main__":
    unittest.main()

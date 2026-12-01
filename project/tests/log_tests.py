"""Check that a logged message ends up in the log file, also when several
processes write to it and it's rotated at midnight.

Writes to a temporary folder, not the real logs/, and cleans up after itself.

Run from the project folder:
    uv run python -m unittest tests.log_tests -v
"""

import logging
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from log_setup import DAYS_TO_KEEP, log_message, setup_logging

DAY = 24 * 60 * 60


class TestLogToFile(unittest.TestCase):
    def test_message_lands_in_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = setup_logging(log_dir=tmp)
            try:
                log_message("hello from the log test")

                for handler in logging.getLogger().handlers:
                    handler.flush()
                contents = log_file.read_text(encoding="utf-8")

                self.assertIn("hello from the log test", contents)
                self.assertIn("INFO", contents)
            finally:
                close_handlers()

    def test_http_client_request_lines_are_left_out(self):
        # The benchmarks call the app through TestClient, which logs with httpx2.
        # A GET /ask line would have the prompt in its URL.
        with tempfile.TemporaryDirectory() as tmp:
            log_file = setup_logging(log_dir=tmp)
            try:
                for name in ("httpx", "httpx2", "httpcore"):
                    logging.getLogger(name).info("HTTP Request: GET http://testserver/ask?prompt=%s", name)
                log_message("our own line")

                for handler in logging.getLogger().handlers:
                    handler.flush()
                contents = log_file.read_text(encoding="utf-8")

                self.assertIn("our own line", contents)
                self.assertNotIn("prompt=", contents)
            finally:
                close_handlers()


@unittest.skipIf(os.name == "nt", "Windows can't rename a file that another process has open")
class TestSeveralProcesses(unittest.TestCase):
    # Every process that imports main has its own handler on app.log: each uvicorn
    # --workers worker, and a benchmark run beside the server.

    def test_the_others_follow_the_first_one_past_midnight(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = file_handlers_of_two_processes(tmp)
            try:
                log(a, "yesterday from a")
                log(b, "yesterday from b")
                a.rolloverAt = b.rolloverAt = int(time.time()) - 1  # midnight has passed
                log(a, "today from a")  # a gets there first and renames app.log
                log(b, "today from b")
                log(a, "more from a")

                (archive,) = Path(tmp).glob("app.log.*")
                self.assertEqual(messages(archive), ["yesterday from a", "yesterday from b"])
                self.assertEqual(messages(Path(tmp) / "app.log"), ["today from a", "today from b", "more from a"])
                self.assertGreater(b.rolloverAt, time.time())  # b rotates again next midnight
            finally:
                close_handlers(a, b)

    def test_one_that_logged_nothing_for_weeks_leaves_the_new_file_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = file_handlers_of_two_processes(tmp)
            try:
                log(b, "b's last line for a while")
                first = noon(DAYS_TO_KEEP + 5)  # (noon: away from midnight, so a clock change can't move a date)
                b.rolloverAt = first
                for day in range(DAYS_TO_KEEP + 1):  # a rotates every day, and the oldest file, b's, is deleted
                    a.rolloverAt = first + day * DAY
                    log(a, f"day {day} from a")
                log(b, "b is back")
                log(a, "a again")

                self.assertEqual(
                    messages(Path(tmp) / "app.log"), [f"day {DAYS_TO_KEEP} from a", "b is back", "a again"]
                )
                self.assertEqual(len(list(Path(tmp).glob("app.log.*"))), DAYS_TO_KEEP)
            finally:
                close_handlers(a, b)

    def test_a_new_file_left_from_an_earlier_day_is_rotated_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = file_handlers_of_two_processes(tmp)
            try:
                log(a, "a before its rollover")
                a.rolloverAt = b.rolloverAt = noon(3)
                log(a, "a after its rollover")
                yesterday = noon(1)
                os.utime(Path(tmp) / "app.log", (yesterday, yesterday))  # a last logged yesterday
                log(b, "b today")

                archives = sorted(Path(tmp).glob("app.log.*"))
                self.assertEqual([messages(p) for p in archives], [["a before its rollover"], ["a after its rollover"]])
                self.assertEqual(messages(Path(tmp) / "app.log"), ["b today"])
            finally:
                close_handlers(a, b)

    def test_two_rolling_over_at_once_keep_yesterdays_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = file_handlers_of_two_processes(tmp)
            try:
                log(a, "yesterday from a")
                a.rolloverAt = b.rolloverAt = int(time.time()) - 1
                renaming, go_on = threading.Event(), threading.Event()

                def slow_rename(source, dest):  # a is about to rename app.log when b gets there too
                    renaming.set()
                    go_on.wait(5)
                    os.rename(source, dest)

                a.rotator = slow_rename
                first = threading.Thread(target=log, args=(a, "today from a"))
                first.start()
                self.assertTrue(renaming.wait(5))
                second = threading.Thread(target=log, args=(b, "today from b"))
                second.start()
                second.join(0.5)
                go_on.set()
                first.join(5)
                second.join(5)

                (archive,) = Path(tmp).glob("app.log.*")
                self.assertEqual(messages(archive), ["yesterday from a"])
                self.assertEqual(sorted(messages(Path(tmp) / "app.log")), ["today from a", "today from b"])
            finally:
                go_on.set()
                close_handlers(a, b)


def file_handlers_of_two_processes(log_dir):
    """The file handlers setup_logging() gives two processes logging to log_dir."""
    root = logging.getLogger()
    handlers = []
    for _ in range(2):
        log_file = setup_logging(log_dir=log_dir)
        # the one writing to log_file, not the file handler pytest keeps on the root logger
        handler = next(h for h in root.handlers if getattr(h, "baseFilename", None) == os.path.abspath(log_file))
        root.removeHandler(handler)  # so the next call sets up another one
        handlers.append(handler)
    return handlers


def log(handler, message):
    handler.handle(logging.LogRecord("app", logging.INFO, __file__, 0, message, None, None))


def messages(path):
    return [line.split(": ", 1)[1] for line in path.read_text(encoding="utf-8").splitlines()]


def noon(days_ago):
    today = time.localtime()
    return int(time.mktime((today.tm_year, today.tm_mon, today.tm_mday - days_ago, 12, 0, 0, 0, 0, -1)))


def close_handlers(*others):
    # close the file handlers so Windows lets the temp folder be deleted
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    for handler in others:  # ones taken off the root logger
        handler.close()


if __name__ == "__main__":
    unittest.main()

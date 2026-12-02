"""Check that a logged message ends up in the log file, also when several
processes write to it and it's rotated at midnight.

Writes to a temporary folder, not the real logs/, and cleans up after itself.

Run from the project folder:
    uv run python -m unittest tests.log_tests -v

TimedRotatingFileHandler differs between Python versions (3.10's handles a
clock change in other places, for one). To run the rotation tests on another
version's as well, without that version installed, point LOGGING_HANDLERS_PY at
a copy of its Lib/logging/handlers.py:
    LOGGING_HANDLERS_PY=/path/to/handlers.py uv run python -m unittest tests.log_tests -v
"""

import calendar
import functools
import importlib.util
import logging
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import log_setup
from log_setup import DAYS_TO_KEEP, log_message, setup_logging

DAY = 24 * 60 * 60
OTHER_HANDLERS_PY = os.environ.get("LOGGING_HANDLERS_PY")
REAL_RENAME, REAL_REMOVE = os.rename, os.remove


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

    def test_a_rename_that_fails_is_tried_again_at_the_next_line(self):
        # the line goes into app.log as it is, rather than being lost
        with tempfile.TemporaryDirectory() as tmp:
            a, b = file_handlers_of_two_processes(tmp)
            try:
                log(a, "yesterday from a")
                a.rolloverAt = b.rolloverAt = int(time.time()) - 1
                with mock.patch("os.rename", side_effect=PermissionError(13, "Permission denied")):
                    log(a, "today from a")
                log(a, "more from a")
                log(b, "today from b")

                (archive,) = Path(tmp).glob("app.log.*")
                self.assertEqual(messages(archive), ["yesterday from a", "today from a"])
                self.assertEqual(messages(Path(tmp) / "app.log"), ["more from a", "today from b"])
            finally:
                close_handlers(a, b)


@unittest.skipIf(os.name == "nt", "Windows can't rename a file that another process has open")
class TestClockChanges(unittest.TestCase):
    # New York's clocks go back from 2:00 to 1:00 on Sun 2026-11-01, and forward
    # from 2:00 to 3:00 on Sun 2026-03-08. The processes log on a fake clock, and
    # the files' modification times follow it.

    def setUp(self):
        self.use_clocks_of("EST5EDT,M3.2.0,M11.1.0")  # New York's rules, so no tz files are needed
        self.now = 0
        for name, fake in (("time", lambda: self.now), ("time_ns", lambda: self.now * 10**9)):
            clock = mock.patch("time." + name, fake)
            clock.start()
            self.addCleanup(clock.stop)
        # TimedRotatingFileHandler with midnight as on Python 3.10, which doesn't allow for
        # a clock change, and without its doRollover, so that on any version these tests
        # fail if _SharedLogFile leaves midnight or the renaming to it
        base = mock.patch.multiple(
            "logging.handlers.TimedRotatingFileHandler", computeRollover=midnight_as_on_3_10, doRollover=not_called
        )
        base.start()
        self.addCleanup(base.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_a_quiet_night_when_the_clocks_go_back(self):
        # Nothing was logged on Sunday before the clocks went back. Saturday's file was
        # named after Friday then, and as that name was taken, app.log was never rotated
        # again (Python 3.10 deleted Friday's file instead).
        a, b = self.two_processes(last_written=at(2026, 10, 30, 9))
        self.log(a, at(2026, 10, 30, 10), "friday")
        self.log(a, at(2026, 10, 31, 0, 0, 5), "saturday from a")
        self.log(b, at(2026, 10, 31, 22), "saturday from b")
        self.log(a, at(2026, 11, 1, 9), "sunday from a")
        self.log(b, at(2026, 11, 1, 9, 0, 1), "sunday from b")
        self.log(a, at(2026, 11, 2, 9), "monday from a")
        self.log(b, at(2026, 11, 2, 9, 0, 1), "monday from b")

        self.assertEqual(
            self.files(),
            {
                "app.log": ["monday from a", "monday from b"],
                "app.log.2026-10-30": ["friday"],
                "app.log.2026-10-31": ["saturday from a", "saturday from b"],
                "app.log.2026-11-01": ["sunday from a", "sunday from b"],
            },
        )
        self.assertEqual((a.rolloverAt, b.rolloverAt), (at(2026, 11, 3), at(2026, 11, 3)))

    def test_ones_that_logged_nothing_for_days_while_the_clocks_went_back(self):
        # Friday's file was named after Thursday, as the clocks had gone back since, and
        # that name was taken
        a, b = self.two_processes(last_written=at(2026, 10, 29, 9))
        self.log(a, at(2026, 10, 29, 10), "thursday")
        self.log(a, at(2026, 10, 30, 0, 0, 5), "friday from a")
        self.log(b, at(2026, 10, 30, 18), "friday from b")
        self.log(a, at(2026, 11, 3, 9), "tuesday from a")
        self.log(b, at(2026, 11, 3, 9, 0, 1), "tuesday from b")

        self.assertEqual(
            self.files(),
            {
                "app.log": ["tuesday from a", "tuesday from b"],
                "app.log.2026-10-29": ["thursday"],
                "app.log.2026-10-30": ["friday from a", "friday from b"],
            },
        )
        self.assertEqual((a.rolloverAt, b.rolloverAt), (at(2026, 11, 4), at(2026, 11, 4)))

    def test_one_that_follows_just_before_the_clocks_go_back(self):
        # On Python 3.10, b's next midnight was 23:00 then. Rotating there, it named
        # Sunday's file after Saturday and deleted Saturday's.
        a, b = self.two_processes(last_written=at(2026, 10, 31, 9))
        self.log(a, at(2026, 10, 31, 10), "saturday from a")
        self.log(b, at(2026, 10, 31, 11), "saturday from b")
        self.log(a, at(2026, 11, 1, 0, 0, 5), "sunday from a")  # a renames Saturday's file
        self.log(b, at(2026, 11, 1, 0, 0, 10), "sunday from b")  # b moves to the new app.log
        self.assertEqual(b.rolloverAt, at(2026, 11, 2))
        self.log(b, at(2026, 11, 1, 23, 30), "sunday night from b")
        self.log(a, at(2026, 11, 1, 23, 45), "sunday night from a")
        self.log(a, at(2026, 11, 2, 0, 0, 5), "monday from a")
        self.log(b, at(2026, 11, 2, 0, 0, 10), "monday from b")

        self.assertEqual(
            self.files(),
            {
                "app.log": ["monday from a", "monday from b"],
                "app.log.2026-10-31": ["saturday from a", "saturday from b"],
                "app.log.2026-11-01": ["sunday from a", "sunday from b", "sunday night from b", "sunday night from a"],
            },
        )

    def test_one_that_follows_on_the_night_the_clocks_go_forward(self):
        # On Python 3.10, b's next midnight was 1:00 then, so its lines from 0:00 to 1:00
        # went into Sunday's file
        a, b = self.two_processes(last_written=at(2026, 3, 7, 9))
        self.log(a, at(2026, 3, 7, 10), "saturday from a")
        self.log(b, at(2026, 3, 7, 11), "saturday from b")
        self.log(a, at(2026, 3, 8, 0, 0, 5), "sunday from a")
        self.log(b, at(2026, 3, 8, 0, 0, 10), "sunday from b")
        self.assertEqual(b.rolloverAt, at(2026, 3, 9))
        self.log(a, at(2026, 3, 9, 0, 0, 5), "monday from a")
        self.log(b, at(2026, 3, 9, 0, 30), "monday from b")

        self.assertEqual(
            self.files(),
            {
                "app.log": ["monday from a", "monday from b"],
                "app.log.2026-03-07": ["saturday from a", "saturday from b"],
                "app.log.2026-03-08": ["sunday from a", "sunday from b"],
            },
        )

    def test_a_night_the_clocks_skip_midnight(self):
        # Havana's go forward from 0:00 to 1:00 on Sun 2026-03-08, so Sunday starts at
        # 1:00. On Python 3.10, the one that had rotated on Saturday made that 23:00, and
        # then named the file after Friday, deleting Friday's.
        self.use_clocks_of("CST5CDT,M3.2.0/0,M11.1.0/1")
        a, b = self.two_processes(last_written=at(2026, 3, 6, 9))
        self.log(a, at(2026, 3, 6, 10), "friday")
        self.log(a, at(2026, 3, 7, 0, 0, 5), "saturday from a")
        self.log(b, at(2026, 3, 7, 0, 0, 10), "saturday from b")
        self.assertEqual((a.rolloverAt, b.rolloverAt), (at(2026, 3, 8, 1), at(2026, 3, 8, 1)))
        self.log(a, at(2026, 3, 7, 23, 30), "saturday night from a")
        self.log(b, at(2026, 3, 7, 23, 45), "saturday night from b")
        self.log(a, at(2026, 3, 8, 1, 0, 5), "sunday from a")
        self.log(b, at(2026, 3, 8, 1, 0, 10), "sunday from b")

        self.assertEqual(
            self.files(),
            {
                "app.log": ["sunday from a", "sunday from b"],
                "app.log.2026-03-06": ["friday"],
                "app.log.2026-03-07": [
                    "saturday from a",
                    "saturday from b",
                    "saturday night from a",
                    "saturday night from b",
                ],
            },
        )

    def test_one_that_starts_just_before_the_clocks_go_back(self):
        a, _ = self.two_processes(last_written=at(2026, 11, 1, 0, 30))
        self.assertEqual(a.rolloverAt, at(2026, 11, 2))  # not 23:00 (Python 3.10)

    def test_one_that_starts_just_before_the_clocks_go_back_half_an_hour(self):
        # Lord Howe Island's go back from 2:00 to 1:30 on Sun 2026-04-05, and
        # TimedRotatingFileHandler moves midnight by an hour or not at all
        self.use_clocks_of("<+1030>-10:30<+11>-11,M10.1.0,M4.1.0")
        a, _ = self.two_processes(last_written=at(2026, 4, 5, 0, 30))
        self.assertEqual(a.rolloverAt, at(2026, 4, 6))  # not 23:30 or 0:30

    def test_a_file_already_there_with_the_days_name_is_kept(self):
        # (one left from before the clock was set back, say) app.log carries on and is
        # rotated at the next midnight. TimedRotatingFileHandler never rotated it again
        # (Python 3.10 deleted the file instead).
        a, b = self.two_processes(last_written=at(2026, 10, 14, 9))
        already_there = self.folder / "app.log.2026-10-14"
        already_there.write_text("2026-10-14 23:00:00 INFO app: already there\n", encoding="utf-8")
        self.log(a, at(2026, 10, 14, 10), "wednesday")
        self.log(a, at(2026, 10, 15, 0, 0, 5), "thursday from a")
        self.log(b, at(2026, 10, 15, 0, 0, 10), "thursday from b")
        self.log(a, at(2026, 10, 16, 0, 0, 5), "friday from a")
        self.log(b, at(2026, 10, 16, 0, 0, 10), "friday from b")

        self.assertEqual(
            self.files(),
            {
                "app.log": ["friday from a", "friday from b"],
                "app.log.2026-10-14": ["already there"],
                "app.log.2026-10-15": ["wednesday", "thursday from a", "thursday from b"],
            },
        )

    def test_utc_midnight_with_utc_on(self):
        # (setup_logging() leaves it off)
        app_log = self.folder / "app.log"
        app_log.touch()
        saturday_evening = at(2026, 10, 31, 22)  # 2:00 on Sunday in UTC
        os.utime(app_log, (saturday_evening, saturday_evening))
        handler = log_setup._SharedLogFile(app_log, when="midnight", utc=True, encoding="utf-8")
        self.addCleanup(handler.close)
        handler.setFormatter(logging.Formatter(log_setup.LOG_FORMAT))
        self.assertEqual(handler.rolloverAt, calendar.timegm((2026, 11, 2, 0, 0, 0)))

        self.log(handler, calendar.timegm((2026, 11, 2, 0, 0, 5)), "monday in UTC")
        self.assertEqual(self.files(), {"app.log": ["monday in UTC"], "app.log.2026-11-01": []})

    def use_clocks_of(self, tz):
        zone = mock.patch.dict(os.environ, {"TZ": tz})
        zone.start()
        self.addCleanup(time.tzset)
        self.addCleanup(zone.stop)
        time.tzset()

    def two_processes(self, last_written):
        """Two processes' file handlers on an app.log last written at last_written."""
        app_log = self.folder / "app.log"
        app_log.touch()
        os.utime(app_log, (last_written, last_written))
        self.now = last_written
        a, b = file_handlers_of_two_processes(self.folder)
        self.addCleanup(close_handlers, a, b)
        return a, b

    def log(self, handler, when, message):
        self.now = when
        log(handler, message)
        os.utime(handler.stream.fileno(), (when, when))  # as if written at that time

    def files(self):
        return {path.name: messages(path) for path in sorted(self.folder.iterdir())}


class TestSeveralProcessesOnWindows(unittest.TestCase):
    # Windows has no fcntl, so no lock either. It can't rename or delete a file that's
    # open (Python opens files without FILE_SHARE_DELETE), and its os.rename never
    # replaces a file. These tests follow those rules on any system: log_setup has no
    # fcntl, and os.rename and os.remove refuse a file a handler or the test has open.

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.handlers, self.open_elsewhere, self.errors = [], [], []
        # (the module _SharedLogFile comes from, which isn't log_setup with LOGGING_HANDLERS_PY set)
        module = sys.modules[log_setup._SharedLogFile.__module__]
        for patch in (
            mock.patch.object(module, "fcntl", None),
            mock.patch("os.rename", self.rename),
            mock.patch("os.remove", self.remove),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.yesterday = noon(1)
        self.yesterdays_file = "app.log." + time.strftime("%Y-%m-%d", time.localtime(self.yesterday))

    def test_the_first_one_past_midnight_renames_the_file(self):
        # Three processes that logged yesterday. When each kept app.log open, the renames
        # failed and the lines were lost until the last of them logged.
        a, b, c = self.processes(3)
        self.log_before_midnight((a, "a0"), (b, "b0"), (c, "c0"))
        lines = [(a, "a1"), (a, "a2"), (b, "b1"), (a, "a3"), (b, "b2"), (c, "c1"), (a, "a4"), (b, "b3")]
        for handler, message in lines:
            log(handler, message)

        yesterdays_lines = ["yesterday", "a0", "b0", "c0"]
        self.assertEqual(self.files(), {"app.log": [m for _, m in lines], self.yesterdays_file: yesterdays_lines})
        self.assertEqual(self.errors, [])
        for handler in (a, b, c):
            self.assertGreater(handler.rolloverAt, time.time())  # rotates again next midnight
        # the clock moves on to it (moving rolloverAt back instead would name the file
        # after yesterday in the first seconds after a midnight)
        with mock.patch("time.time", return_value=max(h.rolloverAt for h in (a, b, c))):
            log(c, "c2")  # the first of them to log renames app.log again
            log(a, "a5")
            log(b, "b4")

        self.assertEqual(
            self.files(),
            {
                "app.log": ["c2", "a5", "b4"],
                "app.log." + time.strftime("%Y-%m-%d"): [m for _, m in lines],
                self.yesterdays_file: yesterdays_lines,
            },
        )
        self.assertEqual(self.errors, [])

    def test_one_that_stays_idle_doesnt_stop_the_others(self):
        # c is an idle uvicorn worker, say, or a server left idle while a benchmark runs
        # beside it. When it kept app.log open, the others' lines were lost until it logged.
        a, b, c = self.processes(3)
        self.log_before_midnight((a, "a0"), (b, "b0"), (c, "c0"))
        lines = [(a, "a1"), (a, "a2"), (b, "b1"), (a, "a3"), (b, "b2")]
        for handler, message in lines:
            log(handler, message)

        self.assertEqual(
            self.files(), {"app.log": [m for _, m in lines], self.yesterdays_file: ["yesterday", "a0", "b0", "c0"]}
        )
        log(c, "c at last")  # moves to the new app.log
        self.assertEqual(messages(self.folder / "app.log"), [m for _, m in lines] + ["c at last"])
        self.assertEqual(self.errors, [])
        self.assertGreater(c.rolloverAt, time.time())

    def test_one_that_hasnt_logged_yet_doesnt_stop_the_others(self):
        # b has set up logging (it imported main, say) but logged nothing yet. When it
        # kept app.log open from the start, a's lines were lost until b logged.
        a, b = self.processes(2)
        self.log_before_midnight((a, "a0"))
        log(a, "a1")

        self.assertEqual(self.files(), {"app.log": ["a1"], self.yesterdays_file: ["yesterday", "a0"]})
        log(b, "b at last")  # moves to the new app.log
        self.assertEqual(messages(self.folder / "app.log"), ["a1", "b at last"])
        self.assertEqual(self.errors, [])

    def test_a_rename_refused_is_tried_again_at_the_next_line(self):
        # app.log is open elsewhere just after midnight (another process writing a line,
        # say), so the line goes into it, and so into yesterday's file
        a, b = self.processes(2)
        with open(self.folder / "app.log", encoding="utf-8") as elsewhere:
            self.open_elsewhere.append(elsewhere)
            log(a, "while it's open")
            self.open_elsewhere.remove(elsewhere)
        self.assertEqual(self.files(), {"app.log": ["yesterday", "while it's open"]})
        log(a, "after")
        log(b, "from b")

        self.assertEqual(
            self.files(), {"app.log": ["after", "from b"], self.yesterdays_file: ["yesterday", "while it's open"]}
        )
        self.assertEqual(self.errors, [])
        for handler in (a, b):
            self.assertGreater(handler.rolloverAt, time.time())

    def test_another_renames_it_after_one_was_refused(self):
        # b goes by the file it wrote to last, not by app.log having been written to
        # after midnight
        a, b = self.processes(2)
        with open(self.folder / "app.log", encoding="utf-8") as elsewhere:
            self.open_elsewhere.append(elsewhere)
            log(a, "while it's open")
            self.open_elsewhere.remove(elsewhere)
        log(b, "from b")
        log(a, "from a")

        self.assertEqual(
            self.files(), {"app.log": ["from b", "from a"], self.yesterdays_file: ["yesterday", "while it's open"]}
        )
        self.assertEqual(self.errors, [])

    def test_two_renaming_at_once_keep_yesterdays_file(self):
        # There's no lock: b renames app.log and writes to a new one just as a renames
        # app.log too, which Windows refuses as yesterday's file is there now
        a, b = self.processes(2)

        def b_gets_there_first(source, dest):
            log(b, "today from b")
            os.rename(source, dest)

        a.rotator = b_gets_there_first
        log(a, "today from a")
        log(a, "more from a")

        self.assertEqual(
            self.files(),
            {"app.log": ["today from b", "today from a", "more from a"], self.yesterdays_file: ["yesterday"]},
        )
        self.assertEqual(self.errors, [])
        for handler in (a, b):
            self.assertGreater(handler.rolloverAt, time.time())

    def test_the_oldest_file_is_deleted(self):
        (a,) = self.processes(1)
        oldest, *others = self.files_from_before(DAYS_TO_KEEP)  # one too many with yesterday's
        log(a, "today")

        self.assertEqual(sorted(self.folder.glob("app.log.*")), others + [self.folder / self.yesterdays_file])
        self.assertEqual(messages(self.folder / "app.log"), ["today"])
        self.assertEqual(self.errors, [])

    def test_an_old_file_that_is_open_is_deleted_at_a_later_midnight(self):
        # someone is reading the oldest file, so Windows won't delete it
        (a,) = self.processes(1)
        oldest, *_ = self.files_from_before(DAYS_TO_KEEP)
        with open(oldest, encoding="utf-8") as reading:
            self.open_elsewhere.append(reading)
            log(a, "today")
            self.open_elsewhere.remove(reading)
        self.assertEqual(self.files().get("app.log"), ["today"])
        self.assertTrue(oldest.exists())
        with mock.patch("time.time", return_value=a.rolloverAt):  # the next midnight
            log(a, "tomorrow")

        self.assertFalse(oldest.exists())
        self.assertEqual(len(list(self.folder.glob("app.log.*"))), DAYS_TO_KEEP)
        self.assertEqual(self.errors, [])

    def processes(self, count):
        """count processes' file handlers, started on an app.log last written yesterday."""
        app_log = self.folder / "app.log"
        day = time.strftime("%Y-%m-%d", time.localtime(self.yesterday))
        app_log.write_text(f"{day} 12:00:00 INFO app: yesterday\n", encoding="utf-8")
        os.utime(app_log, (self.yesterday, self.yesterday))
        handlers = file_handlers_of_processes(self.folder, count)
        self.addCleanup(close_handlers, *handlers)
        for handler in handlers:
            handler.handleError = lambda record: self.errors.append((record.getMessage(), sys.exc_info()[1]))
        self.handlers += handlers
        return handlers

    def log_before_midnight(self, *lines):
        """Log those (handler, message) lines as if it were still yesterday."""
        for handler, message in lines:
            midnight, handler.rolloverAt = handler.rolloverAt, int(time.time()) + DAY
            log(handler, message)
            handler.rolloverAt = midnight
        os.utime(self.folder / "app.log", (self.yesterday, self.yesterday))

    def files_from_before(self, days):
        """Files from that many days before yesterday, oldest first."""
        paths = []
        for days_ago in range(days + 1, 1, -1):
            paths.append(self.folder / ("app.log." + time.strftime("%Y-%m-%d", time.localtime(noon(days_ago)))))
            paths[-1].write_text(f"2026-01-01 12:00:00 INFO app: {days_ago} days ago\n", encoding="utf-8")
        return paths

    def rename(self, source, dest):
        self.refuse_if_open(source)
        if os.path.exists(dest):
            raise FileExistsError(17, "[WinError 183] Cannot create a file when that file already exists", source)
        REAL_RENAME(source, dest)

    def remove(self, path):
        self.refuse_if_open(path)
        REAL_REMOVE(path)

    def refuse_if_open(self, path):
        streams = [h.stream for h in self.handlers if h.stream is not None] + self.open_elsewhere
        if any(os.path.samestat(os.fstat(stream.fileno()), os.stat(path)) for stream in streams):
            raise PermissionError(
                13, "[WinError 32] The process cannot access the file because it is being used by another process", path
            )

    def files(self):
        return {path.name: messages(path) for path in sorted(self.folder.iterdir())}


class OnOtherHandlers:
    """Runs a test class's tests with log_setup._SharedLogFile built on the
    TimedRotatingFileHandler of the handlers.py that LOGGING_HANDLERS_PY names, as
    it is (TestClockChanges' stand-ins only replace this Python's)."""

    def setUp(self):
        other = mock.patch.object(log_setup, "_SharedLogFile", shared_log_file_on(OTHER_HANDLERS_PY))
        other.start()
        self.addCleanup(other.stop)
        super().setUp()


@unittest.skipUnless(OTHER_HANDLERS_PY, "LOGGING_HANDLERS_PY isn't set")
class TestSeveralProcessesOnOtherHandlers(OnOtherHandlers, TestSeveralProcesses):
    pass


@unittest.skipUnless(OTHER_HANDLERS_PY, "LOGGING_HANDLERS_PY isn't set")
class TestClockChangesOnOtherHandlers(OnOtherHandlers, TestClockChanges):
    pass


@unittest.skipUnless(OTHER_HANDLERS_PY, "LOGGING_HANDLERS_PY isn't set")
class TestSeveralProcessesOnWindowsOnOtherHandlers(OnOtherHandlers, TestSeveralProcessesOnWindows):
    pass


@functools.lru_cache(maxsize=None)
def shared_log_file_on(handlers_py):
    """log_setup._SharedLogFile, built on the TimedRotatingFileHandler in handlers_py."""
    handlers = load_module("other_logging_handlers", handlers_py)
    with mock.patch("logging.handlers.TimedRotatingFileHandler", handlers.TimedRotatingFileHandler):
        return load_module("log_setup_on_other_handlers", log_setup.__file__)._SharedLogFile


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def file_handlers_of_two_processes(log_dir):
    """The file handlers setup_logging() gives two processes logging to log_dir."""
    return file_handlers_of_processes(log_dir, 2)


def file_handlers_of_processes(log_dir, count):
    """The file handlers setup_logging() gives count processes logging to log_dir."""
    root = logging.getLogger()
    handlers = []
    for _ in range(count):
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


def at(year, month, day, hour=0, minute=0, second=0):
    """That local time, in seconds since 1970."""
    return int(time.mktime((year, month, day, hour, minute, second, 0, 0, -1)))


def midnight_as_on_3_10(handler, current_time):
    """TimedRotatingFileHandler.computeRollover for when="midnight" on Python 3.10: the
    next midnight as if the clocks didn't change (its doRollover moves it if they do)."""
    t = time.gmtime(current_time) if handler.utc else time.localtime(current_time)
    return current_time + DAY - (t.tm_hour * 60 + t.tm_min) * 60 - t.tm_sec


def not_called(handler):
    raise AssertionError("TimedRotatingFileHandler.doRollover was called")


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

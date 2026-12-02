"""General app logging (separate from the per-request rows in the db).

Call setup_logging() once at startup (main.py does this). After that, log from
any file with either:
    log_message("something happened")          # quick helper below
or the standard way:
    logger = logging.getLogger(__name__)
    logger.info("something happened")

Lines look like:
    2026-10-07 14:32:01 INFO main: something happened

Logs go to project/logs/app.log. At midnight the file is renamed to
app.log.YYYY-MM-DD and a fresh app.log is started, keeping the last 14 days.
Several processes can log there at once (each uvicorn --workers worker, or a
benchmark run beside the server): the first to log after midnight renames the
file and the others move to the new one. On Windows a file can't be renamed
while another process has it open (writing a line, or reading app.log): if one
does at that moment, the line is written to the old file instead of being lost,
and the next line tries again. So lines from after midnight can end up in the
day before's file, or, if no process that logged before midnight logs again,
the day before's lines end up in the next day's file. logs/ is gitignored.
"""

import logging
import os
import time
from contextlib import contextmanager
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows: no lock (see _rollover_lock), and app.log is closed between lines
    fcntl = None

LOG_DIR = Path(__file__).parent / "logs"
LOG_FILE_NAME = "app.log"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DAYS_TO_KEEP = 14
_DAY = 24 * 60 * 60

# marks the handlers we added so calling setup_logging() again doesn't duplicate them
_HANDLER_TAG = "_token_minimizer_handler"

_app_logger = logging.getLogger("app")


class _SharedLogFile(TimedRotatingFileHandler):
    """TimedRotatingFileHandler (when="midnight") for a file that other processes
    write to as well.

    Every process that imports main has one of these on app.log. The first one
    past midnight renames the file. TimedRotatingFileHandler in the others then
    finds app.log.<date> already there and does nothing (Python 3.10 deletes it),
    so they'd write into the old file until it's deleted, and never rotate again.

    Midnight, and the date in the renamed file's name, are worked out by the
    calendar, the same way on every Python version. TimedRotatingFileHandler
    works both out as if every day had 24 hours, moved by an hour if the clocks
    change in between. If nothing was logged on Sunday before the clocks went
    back, Saturday's file got Friday's name, which was taken, so app.log wasn't
    rotated again (Python 3.10 deleted Friday's file). Python 3.10 moves
    midnight only in doRollover, so a process starting or moving to the new
    app.log that night rotated an hour early or late.

    Windows can't rename a file that any process has open (Python opens files
    without FILE_SHARE_DELETE), so without fcntl (on Windows) app.log is open
    only while a line is written to it, and doRollover compares app.log with the
    file the last line went to. If the rename fails anyway (another process has
    app.log open at that moment, or renamed it first), the line goes into app.log
    as it is, and the next one tries again. A line is still lost if its process
    opens app.log in the instant another one renames it, as Windows refuses the
    open then (trying again would need a sleep while logging).
    """

    _file = None  # os.stat of the file it writes to (on Windows that's closed between lines)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if fcntl is None:
            self._close_until_the_next_line()

    def _open(self):
        stream = super()._open()
        self._file = os.fstat(stream.fileno())
        return stream

    def emit(self, record):
        super().emit(record)
        if fcntl is None:
            try:
                self._close_until_the_next_line()
            except Exception:
                self.handleError(record)

    def _close_until_the_next_line(self):
        if self.stream is not None:
            stream, self.stream = self.stream, None
            stream.close()

    def computeRollover(self, currentTime):
        if self.utc:
            return (int(currentTime) // _DAY + 1) * _DAY
        # the first second of a later day than currentTime's: midnight, or the time the
        # clocks jump to if they skip it (time.mktime of the next day's 0:00 can be off,
        # or fail, on a night the clocks change at midnight)
        today = time.localtime(currentTime)[:3]
        before, after = int(currentTime), int(currentTime) + 2 * _DAY
        while after - before > 1:
            middle = (before + after) // 2
            if time.localtime(middle)[:3] > today:
                after = middle
            else:
                before = middle
        return after

    def doRollover(self):
        with _rollover_lock(os.path.dirname(self.baseFilename)):
            if self._file is not None and _same_file(self._file, self.baseFilename):
                self._rename_for_the_day()
                return
            # app.log isn't the file this process writes to, so another one has rotated
            # it: carry on in the new app.log, and rotate that if a process starting
            # now would
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            self.stream = self._open()
            self.rolloverAt = self.computeRollover(int(os.stat(self.baseFilename).st_mtime))
            if int(time.time()) >= self.rolloverAt:
                self._rename_for_the_day()

    def _rename_for_the_day(self):
        """Rename app.log to app.log.<the day before rolloverAt>, delete the oldest
        such files past backupCount, and start a new app.log."""
        now = int(time.time())
        last_second = self.rolloverAt - 1
        day = time.gmtime(last_second) if self.utc else time.localtime(last_second)
        name = self.rotation_filename(self.baseFilename + "." + time.strftime(self.suffix, day))
        # a file with that name already there (from before the clock was set back, say)
        # is never replaced: app.log carries on, and is renamed at the next midnight
        if not os.path.exists(name):
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            try:
                self.rotate(self.baseFilename, name)
            except OSError:
                # (on Windows, another process has it open, or renamed it first) the
                # line goes into app.log as it is, and the next one tries again
                self.stream = self._open()
                return
            if self.backupCount > 0:
                for old in self.getFilesToDelete():
                    try:
                        os.remove(old)
                    except OSError:
                        pass  # (open in another process, on Windows) deleted at a later midnight
            self.stream = self._open()
        self.rolloverAt = self.computeRollover(now)


def _same_file(stat, path):
    try:
        return os.path.samestat(stat, os.stat(path))
    except FileNotFoundError:
        return False


@contextmanager
def _rollover_lock(folder):
    # two processes past midnight at the same moment would both rename app.log,
    # and the second rename would replace the day's file with the first one's new one.
    # Windows has no flock, but there the second finds the day's file there already,
    # or its rename fails, as Windows' os.rename never replaces a file
    fd = None
    if fcntl is not None:
        try:
            fd = os.open(folder, os.O_RDONLY)
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            pass  # a filesystem without locks: rotate without one
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)


def setup_logging(log_dir=None, level=logging.INFO):
    """Send all log messages to logs/app.log (rotated daily) and the terminal.

    Returns the path of the log file. log_dir is only there so tests can write
    somewhere temporary instead of the real logs/ folder.
    """
    log_dir = Path(log_dir) if log_dir else LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / LOG_FILE_NAME

    root = logging.getLogger()
    root.setLevel(level)

    # already set up for this file: nothing to do
    ours = [h for h in root.handlers if getattr(h, _HANDLER_TAG, False)]
    if any(getattr(h, "baseFilename", None) == str(log_file.resolve()) for h in ours):
        return log_file

    # set up before with a different folder (e.g. in tests): replace those handlers
    for handler in ours:
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    file_handler = _SharedLogFile(log_file, when="midnight", backupCount=DAYS_TO_KEEP, encoding="utf-8")
    console_handler = logging.StreamHandler()

    for handler in (file_handler, console_handler):
        handler.setFormatter(formatter)
        setattr(handler, _HANDLER_TAG, True)
        root.addHandler(handler)

    # the http libraries log every request at INFO, which drowns out our own lines,
    # and a GET /ask URL has the prompt in it (httpx2 is the one FastAPI's TestClient
    # uses, which the benchmarks call the app through)
    for name in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    # fastapi dev's file watcher logs "1 change detected" for every file change,
    # including writes to logs/app.log itself, so it loops forever without this
    logging.getLogger("watchfiles").setLevel(logging.WARNING)

    return log_file


def log_message(message, level=logging.INFO):
    """Log one line; date, time and level are added automatically."""
    _app_logger.log(level, message)

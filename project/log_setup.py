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
file and the others move to the new one. logs/ is gitignored.
"""

import logging
import os
import time
from contextlib import contextmanager
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows, which can't rename a file another process has open anyway
    fcntl = None

LOG_DIR = Path(__file__).parent / "logs"
LOG_FILE_NAME = "app.log"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DAYS_TO_KEEP = 14

# marks the handlers we added so calling setup_logging() again doesn't duplicate them
_HANDLER_TAG = "_token_minimizer_handler"

_app_logger = logging.getLogger("app")


class _SharedLogFile(TimedRotatingFileHandler):
    """TimedRotatingFileHandler for a file that other processes write to as well.

    Every process that imports main has one of these on app.log. The first one
    past midnight renames the file. TimedRotatingFileHandler in the others then
    finds app.log.<date> already there and does nothing (Python 3.10 deletes it),
    so they'd write into the old file until it's deleted, and never rotate again.
    """

    def doRollover(self):
        with _rollover_lock(os.path.dirname(self.baseFilename)):
            if self.stream is not None and _same_file(self.stream, self.baseFilename):
                super().doRollover()
                return
            # app.log isn't the file this process has open, so another one has rotated
            # it: carry on in the new app.log, and rotate that if a process starting
            # now would
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            self.stream = self._open()
            self.rolloverAt = self.computeRollover(int(os.stat(self.baseFilename).st_mtime))
            if int(time.time()) >= self.rolloverAt:
                super().doRollover()


def _same_file(stream, path):
    try:
        return os.path.samestat(os.fstat(stream.fileno()), os.stat(path))
    except FileNotFoundError:
        return False


@contextmanager
def _rollover_lock(folder):
    # two processes past midnight at the same moment would both rename app.log,
    # and the second rename would replace the day's file with the first one's new one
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

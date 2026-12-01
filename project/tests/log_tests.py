"""Check that a logged message ends up in the log file.

Writes to a temporary folder, not the real logs/, and cleans up after itself.

Run from the project folder:
    uv run python -m unittest tests.log_tests -v
"""

import logging
import tempfile
import unittest

from log_setup import log_message, setup_logging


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


def close_handlers():
    # close the file handlers so Windows lets the temp folder be deleted
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    unittest.main()

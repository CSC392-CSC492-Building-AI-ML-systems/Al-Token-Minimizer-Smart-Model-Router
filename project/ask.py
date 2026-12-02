"""Command-line client for the local compression proxy."""

import argparse
import json
import math
import os
import sys
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import dotenv_values

from compressor.pipeline import PIPELINES, resolve_stages
from kb.chunk import CHUNKERS, DEFAULT_STRATEGY as DEFAULT_KB_STRATEGY

BASE = "http://127.0.0.1:8000"
ENV_FILE = Path(__file__).with_name(".env")  # where the server reads its settings
# The GEMINI_TIMEOUT_SECONDS the server accepts: main.py's MIN_TIMEOUT_SECONDS and
# MAX_TIMEOUT_SECONDS (ask.py doesn't import main, which sets up the whole server)
MIN_TIMEOUT_SECONDS = 10
MAX_TIMEOUT_SECONDS = 86_400


def server_setting(name):
    """The server's setting `name` as it reads it: from the environment, else from .env (or None)."""
    return os.environ.get(name, dotenv_values(ENV_FILE).get(name))


def ask_timeout():
    """Seconds to wait for POST /ask: until the server has answered, or has sent its 504
    after a Gemini call timed out, but not forever.

    The server makes up to five Gemini calls in a row, each allowed GEMINI_TIMEOUT_SECONDS:
    it counts the tokens of the prompt and of the system prompt, before and after
    compression, then asks for the reply. The minute on top is for the rest (knowledge
    base, caches, compression). A value the server would refuse counts as its default.
    """
    try:
        seconds = float(server_setting("GEMINI_TIMEOUT_SECONDS") or 120)
    except ValueError:
        seconds = 120
    if not MIN_TIMEOUT_SECONDS <= seconds <= MAX_TIMEOUT_SECONDS:  # (NaN too)
        seconds = 120
    return math.ceil(5 * seconds + 60)


def cli(argv=None):
    parser = argparse.ArgumentParser(description="Send a prompt to the FastAPI Gemini proxy")
    parser.add_argument("prompt", nargs="*", help="prompt text (or pipe via stdin)")
    parser.add_argument("--system", help="optional system instruction")
    compression = parser.add_mutually_exclusive_group()
    compression.add_argument("--compression", choices=sorted(PIPELINES), help="default: server configuration")
    compression.add_argument("--stages", nargs="*", help="ordered stage names; use -- before a following prompt")
    parser.add_argument("--cache", choices=("off", "use", "refresh"), default="off",
                        help="reuse exact replies, refresh one, or bypass the cache (default: off)")
    parser.add_argument("--kb", action="store_true",
                        help=f"add knowledge-base chunks before the prompt ({DEFAULT_KB_STRATEGY} chunking)")
    parser.add_argument("--kb-strategy", choices=sorted(CHUNKERS),
                        help="use the knowledge base with this chunking strategy instead (implies --kb)")
    parser.add_argument("--usage", action="store_true", help="show stored telemetry totals instead")
    args = parser.parse_args(argv)
    if args.stages is not None:
        try:
            args.stages = list(resolve_stages(args.stages))
        except ValueError as exc:
            parser.error(str(exc))

    if args.usage:
        if (args.prompt or args.system is not None or args.compression is not None
                or args.stages is not None or args.cache != "off" or args.kb or args.kb_strategy is not None):
            parser.error("--usage cannot be combined with a prompt, --system, --compression, --stages, --cache "
                         "or --kb")
        request = Request(f"{BASE}/telemetry/summary", headers={"Accept": "application/json"})
        timeout = 10
    else:
        try:
            # Preserve stdin whitespace, which can be significant in source code and
            # is part of the exact-match cache identity.
            prompt = " ".join(args.prompt) if args.prompt else sys.stdin.read()
            # Bytes the terminal's encoding can't read fail to decode, or in a C locale
            # come in as half surrogate pairs, which the proxy refuses
            for text in (prompt, args.system or ""):
                text.encode("utf-8")
        except UnicodeError:
            parser.error("the prompt isn't text in this terminal's encoding (save the file as UTF-8)")
        if not prompt.strip():
            parser.error("No prompt given.")
        body = {"prompt": prompt, "cache": args.cache}
        if args.system is not None:
            body["system"] = args.system
        if args.stages is not None:
            body["stages"] = args.stages
        elif args.compression is not None:
            body["compression"] = args.compression
        if args.kb_strategy is not None:
            body["kb_strategy"] = args.kb_strategy
        elif args.kb:
            body["kb"] = True
        request = Request(
            f"{BASE}/ask",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        timeout = ask_timeout()

    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read())
    except HTTPError as exc:
        # Error bodies and reasons can echo prompts or answers. Print only the
        # status, never provider bodies or exception text.
        print(f"Request failed: proxy returned HTTP {exc.code}.", file=sys.stderr)
        return 1
    except (URLError, TimeoutError, OSError, HTTPException):
        print("Request failed: could not reach the proxy.", file=sys.stderr)
        return 1
    except (json.JSONDecodeError, UnicodeDecodeError):
        print("Request failed: proxy returned invalid JSON.", file=sys.stderr)
        return 1
    try:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except UnicodeEncodeError:
        # e.g. Windows writes a redirected stdout in cp1252, which has no emoji.
        # The \u escapes are the same JSON.
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())

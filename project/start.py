"""One command to set up and start everything: API key, Redis, KB index, server and UI.

From the project folder:

    uv run python start.py

It is safe to run again: each step is skipped when it's already done.

    1. .env        made from .env.example; asks for your Gemini API key if it's missing
    2. Redis       docker compose up -d, then waits for PONG (semantic cache)
    3. KB index    built once with python -m kb.embed --strategy all
    4. Server      uvicorn main:app on http://127.0.0.1:8000 (API docs at /docs)
    5. UI          streamlit run ui.py on http://127.0.0.1:8501, opened in your browser

Ctrl+C stops the server and the UI. Redis keeps running (docker compose stop
stops it). Options: --no-redis (skip Docker; the semantic cache is off),
--no-ui (server only), --no-browser (don't open a browser tab).
Server and UI output goes to logs/server.out and logs/ui.out.
"""

import argparse
import getpass
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE / ".env"
ENV_EXAMPLE = HERE / ".env.example"
INDEX_DIR = HERE / "kb" / "index"
STRATEGIES = ("semantic", "sliding", "token")
LOG_DIR = HERE / "logs"
SERVER_PORT = 8000
UI_PORT = 8501
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}"
UI_URL = f"http://127.0.0.1:{UI_PORT}"  # ui.py listens on 127.0.0.1 only (.streamlit/config.toml)
PLACEHOLDER_KEYS = {"", "your-key-here"}
PROCESSES = []  # the server and UI, stopped on exit (even one that failed to start)


def step(text):
    print(f"\n==> {text}", flush=True)


def ok(text):
    print(f"    OK  {text}", flush=True)


def warn(text):
    print(f"    !!  {text}", flush=True)


# ------------------------------------------------------------------ 1. .env
def _read_key():
    for line in ENV.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() == "GEMINI_API_KEY":
            return value.strip().strip("\"'")
    return ""


def _write_key(key):
    lines = ENV.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.partition("=")[0].strip() == "GEMINI_API_KEY":
            lines[i] = f"GEMINI_API_KEY={key}"
            break
    else:
        lines.insert(0, f"GEMINI_API_KEY={key}")
    ENV.write_text("\n".join(lines) + "\n", encoding="utf-8")


def setup_env():
    step("API key (.env)")
    if not ENV.exists():
        shutil.copyfile(ENV_EXAMPLE, ENV)
        ok("made .env from .env.example")
    if _read_key() not in PLACEHOLDER_KEYS:
        ok("GEMINI_API_KEY is set in .env")
        return
    if not sys.stdin.isatty():
        sys.exit("GEMINI_API_KEY isn't set. Put it in project/.env, or run this in a terminal to be asked for it.")
    print("    A Gemini API key is needed. Get one at https://aistudio.google.com/apikey")
    while True:
        key = getpass.getpass("    Paste your GEMINI_API_KEY (input is hidden): ").strip()
        if key not in PLACEHOLDER_KEYS:
            break
        print("    The key can't be empty.")
    _write_key(key)
    ok("saved to .env (it's gitignored)")


# ----------------------------------------------------------------- 2. Redis
def _redis_ping():
    result = subprocess.run(
        ["docker", "exec", "redis-cache", "redis-cli", "ping"], capture_output=True, text=True
    )
    return result.returncode == 0 and "PONG" in result.stdout


def setup_redis():
    step("Redis (Docker) for the semantic cache")
    if shutil.which("docker") is None:
        warn("Docker isn't installed: https://www.docker.com/products/docker-desktop/")
        warn("Continuing without Redis. Everything works except the semantic cache.")
        return False
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        warn("Docker is installed but not running. Open Docker Desktop, wait for it to start, then run this again.")
        warn("Continuing without Redis. Everything works except the semantic cache.")
        return False
    print("    docker compose up -d (the first time downloads the Redis image)", flush=True)
    if subprocess.run(["docker", "compose", "up", "-d"], cwd=HERE).returncode != 0:
        warn("docker compose up -d failed (see above). Continuing without the semantic cache.")
        return False
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if _redis_ping():
            ok("Redis answers PONG on localhost:6379")
            return True
        time.sleep(1)
    warn("Redis didn't answer within 60s (docker compose logs redis). Continuing without the semantic cache.")
    return False


# -------------------------------------------------------------- 3. KB index
def setup_kb_index():
    step("Knowledge-base index")
    missing = [s for s in STRATEGIES if not (INDEX_DIR / s / "index.json").exists()]
    if not missing:
        ok("already built (kb/index/)")
        return
    print("    Building it once (downloads a ~130 MB embedding model the first time, about a minute)", flush=True)
    if subprocess.run([sys.executable, "-m", "kb.embed", "--strategy", "all"], cwd=HERE).returncode != 0:
        warn("Building the index failed (see above). Requests with the knowledge base on will fail.")
    else:
        ok("built")


# ------------------------------------------------------- 4/5. server and UI
def _port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _wait_for(url, process, seconds, log):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
            sys.exit(f"It stopped during startup. Last lines of {log}:\n\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    sys.exit(f"It didn't answer at {url} within {seconds}s, see {log}")


def _start(command, log):
    LOG_DIR.mkdir(exist_ok=True)
    out = open(log, "w", encoding="utf-8")  # kept open for the child's lifetime
    process = subprocess.Popen(command, cwd=HERE, stdout=out, stderr=subprocess.STDOUT)
    PROCESSES.append(process)
    return process


def start_server():
    step(f"Server on {SERVER_URL}")
    if _port_in_use(SERVER_PORT):
        sys.exit(f"Port {SERVER_PORT} is already in use. Stop whatever is using it (maybe an earlier run) and try again.")
    log = LOG_DIR / "server.out"
    process = _start(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(SERVER_PORT)], log
    )
    print("    starting (loads the embedding model, up to a minute the first time)", flush=True)
    _wait_for(f"{SERVER_URL}/kb/status", process, 180, log)
    ok(f"running, API docs at {SERVER_URL}/docs")
    return process


def start_ui(open_browser):
    step(f"UI on {UI_URL}")
    if _port_in_use(UI_PORT):
        sys.exit(f"Port {UI_PORT} is already in use. Stop whatever is using it (maybe an earlier run) and try again.")
    log = LOG_DIR / "ui.out"
    process = _start(
        [sys.executable, "-m", "streamlit", "run", "ui.py", "--server.port", str(UI_PORT),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        log,
    )
    _wait_for(UI_URL, process, 60, log)
    ok("running")
    if open_browser:
        webbrowser.open(UI_URL)
    return process


def main():
    parser = argparse.ArgumentParser(description="Set up and start the token minimizer (server, UI, Redis).")
    parser.add_argument("--no-redis", action="store_true", help="skip Docker/Redis; the semantic cache is off")
    parser.add_argument("--no-ui", action="store_true", help="start the server only")
    parser.add_argument("--no-browser", action="store_true", help="don't open the UI in a browser")
    args = parser.parse_args()
    os.chdir(HERE)
    # a plain `kill` (SIGTERM) stops the server and UI too, like Ctrl+C
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))

    setup_env()
    redis_up = False if args.no_redis else setup_redis()
    setup_kb_index()

    try:
        start_server()
        if not args.no_ui:
            start_ui(open_browser=not args.no_browser)
        print(
            "\n" + "=" * 64
            + f"\n  Ready.\n"
            + (f"  UI:        {UI_URL}\n" if not args.no_ui else "")
            + f"  API docs:  {SERVER_URL}/docs\n"
            + f"  Semantic cache: {'on (Redis)' if redis_up else 'OFF (Redis not running)'}\n"
            + "  Feature walkthrough: TA_GUIDE.md in the repo root\n"
            + "  Logs: logs/server.out, logs/ui.out, logs/app.log\n"
            + "  Ctrl+C stops the server and UI (Redis keeps running: docker compose stop)\n"
            + "=" * 64,
            flush=True,
        )
        while all(p.poll() is None for p in PROCESSES):
            time.sleep(1)
        warn("The server or UI stopped on its own, see logs/server.out and logs/ui.out")
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        for p in PROCESSES:
            if p.poll() is None:
                p.terminate()
        for p in PROCESSES:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()

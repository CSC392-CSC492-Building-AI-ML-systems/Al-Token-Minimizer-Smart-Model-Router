"""CLI request contracts with a mocked local HTTP transport."""

import io
import json
import socket
from http.client import BadStatusLine
from urllib.error import HTTPError, URLError

import pytest

import ask


@pytest.fixture(autouse=True)
def env_file(monkeypatch, tmp_path):
    """The server's defaults, not the developer's own .env or environment."""
    monkeypatch.delenv("GEMINI_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(ask, "ENV_FILE", tmp_path / ".env")
    return tmp_path / ".env"


@pytest.fixture
def transport(monkeypatch):
    sent = []

    def open_request(request, timeout):
        sent.append((request, timeout))
        return io.BytesIO(json.dumps({"text": "answer", "request_id": "id", "cache_status": "miss"}).encode())

    monkeypatch.setattr(ask, "urlopen", open_request)
    return sent


def test_posts_compression_system_and_cache_options(transport, capsys):
    result = ask.cli(["--compression", "full", "--cache", "use", "--system", "Be brief.",
                      "Explain", "caching"])
    assert result == 0
    [(request, timeout)] = transport
    assert request.full_url == "http://127.0.0.1:8000/ask"
    assert request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"
    assert timeout == 5 * 120 + 60  # see test_ask_waits_for_the_servers_timeout
    assert json.loads(request.data) == {"prompt": "Explain caching", "system": "Be brief.",
                                        "compression": "full", "cache": "use"}
    assert json.loads(capsys.readouterr().out)["text"] == "answer"


@pytest.mark.parametrize("gemini_timeout", ["120", "300"])
def test_ask_waits_for_the_servers_timeout(transport, monkeypatch, gemini_timeout):
    # The server makes up to 5 Gemini calls in a row for one /ask (4 token counts,
    # then the reply), each allowed GEMINI_TIMEOUT_SECONDS, and answers 504 after a timeout
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", gemini_timeout)
    assert ask.cli(["Hello"]) == 0
    [(_, timeout)] = transport
    assert 5 * float(gemini_timeout) < timeout < float("inf")


def test_ask_reads_the_servers_timeout_from_its_env_file(transport, monkeypatch, env_file):
    env_file.write_text("GEMINI_TIMEOUT_SECONDS=300\n")
    assert ask.cli(["Hello"]) == 0
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "200")  # the environment wins, as for the server
    assert ask.cli(["Hello"]) == 0
    assert [timeout for _, timeout in transport] == [5 * 300 + 60, 5 * 200 + 60]


@pytest.mark.parametrize("gemini_timeout", ["", "soon", "5", "nan", "86401", "2e9", "1e10", "inf"])
def test_a_timeout_the_server_refuses_counts_as_its_default(transport, monkeypatch, gemini_timeout):
    # Over a day the server doesn't start. 5 x 2e9 + 60 seconds is more than a
    # socket can wait, so urlopen raised an OverflowError, and ask.py crashed
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", gemini_timeout)
    assert ask.cli(["Hello"]) == 0
    [(_, timeout)] = transport
    assert timeout == 5 * 120 + 60


def test_ask_waits_for_the_longest_timeout_the_server_allows(transport, monkeypatch):
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "86400")
    assert ask.cli(["Hello"]) == 0
    [(_, timeout)] = transport
    assert timeout == 5 * 86400 + 60


def test_defaults_honor_server_compression_and_bypass_cache(transport):
    assert ask.cli(["Hello"]) == 0
    [(request, _)] = transport
    assert json.loads(request.data) == {"prompt": "Hello", "cache": "off"}


def test_stdin_code_whitespace_is_preserved(transport, monkeypatch):
    prompt = "\n```python\ndef hello():\n    return 'hi'\n```\n"
    monkeypatch.setattr(ask.sys, "stdin", io.StringIO(prompt))
    assert ask.cli(["--compression", "code", "--cache", "refresh"]) == 0
    [(request, _)] = transport
    assert json.loads(request.data) == {"prompt": prompt, "compression": "code", "cache": "refresh"}


def test_explicit_ordered_stages_are_sent_without_preset(transport):
    assert ask.cli(["Explain this", "--stages", "code", "concise"]) == 0
    [(request, _)] = transport
    assert json.loads(request.data) == {"prompt": "Explain this", "stages": ["code", "concise"], "cache": "off"}


def test_empty_stages_explicitly_overrides_server_default(transport, monkeypatch):
    monkeypatch.setattr(ask.sys, "stdin", io.StringIO("Unchanged prompt\n"))
    assert ask.cli(["--stages"]) == 0
    [(request, _)] = transport
    assert json.loads(request.data) == {"prompt": "Unchanged prompt\n", "stages": [], "cache": "off"}


def test_double_dash_separates_stage_names_from_prompt(transport):
    assert ask.cli(["--stages", "concise", "code", "--", "Explain", "this"]) == 0
    [(request, _)] = transport
    assert json.loads(request.data)["stages"] == ["concise", "code"]
    assert json.loads(request.data)["prompt"] == "Explain this"


def test_kb_flag_asks_for_the_default_strategy(transport):
    assert ask.cli(["--kb", "How", "do", "I", "test?"]) == 0
    [(request, _)] = transport
    assert json.loads(request.data) == {"prompt": "How do I test?", "cache": "off", "kb": True}


def test_kb_strategy_flag_sends_the_strategy(transport):
    assert ask.cli(["--kb-strategy", "sliding", "How do I test?"]) == 0
    [(request, _)] = transport
    assert json.loads(request.data) == {"prompt": "How do I test?", "cache": "off", "kb_strategy": "sliding"}


def test_usage_requests_existing_summary_endpoint(transport):
    assert ask.cli(["--usage"]) == 0
    [(request, timeout)] = transport
    assert request.full_url == "http://127.0.0.1:8000/telemetry/summary"
    assert request.get_method() == "GET"
    assert request.data is None
    assert timeout == 10


@pytest.mark.parametrize("argv", [
    ["--compression", "unknown", "hello"],
    ["--cache", "forever", "hello"],
    ["--previous", "not-supported", "hello"],
    ["--usage", "hello"],
    ["--usage", "--system", "ignored"],
    ["--usage", "--stages"],
    ["--usage", "--kb"],
    ["--kb-strategy", "unknown", "hello"],
    ["--stages", "unknown-stage"],
    ["--compression", "full", "--stages", "code"],
])
def test_invalid_or_unsupported_options_fail_before_network(transport, argv):
    with pytest.raises(SystemExit) as exc:
        ask.cli(argv)
    assert exc.value.code == 2
    assert transport == []


@pytest.mark.parametrize("stages", [["code", "code"], ["code", "concise", "passthrough", "code"]])
def test_a_stage_named_twice_fails_before_network(transport, capsys, stages):
    with pytest.raises(SystemExit) as exc:
        ask.cli(["--stages", *stages, "--", "hello"])
    assert exc.value.code == 2
    assert "['code'] named more than once" in capsys.readouterr().err
    assert transport == []


def test_empty_prompt_fails_before_network(transport, monkeypatch):
    monkeypatch.setattr(ask.sys, "stdin", io.StringIO("  \n"))
    with pytest.raises(SystemExit) as exc:
        ask.cli([])
    assert exc.value.code == 2
    assert transport == []


@pytest.mark.parametrize("errors", ["strict", "surrogateescape"])  # a UTF-8 terminal, a C locale
def test_stdin_that_isnt_text_fails_before_network(transport, monkeypatch, capsys, errors):
    latin1 = io.BytesIO("café\n".encode("latin-1"))
    monkeypatch.setattr(ask.sys, "stdin", io.TextIOWrapper(latin1, encoding="utf-8", errors=errors))
    with pytest.raises(SystemExit) as exc:
        ask.cli([])
    assert exc.value.code == 2
    assert transport == []
    assert "save the file as UTF-8" in capsys.readouterr().err


def test_an_argument_that_isnt_text_fails_before_network(transport):
    with pytest.raises(SystemExit) as exc:
        ask.cli(["caf\udce9"])  # what a C locale makes of a Latin-1 byte on the command line
    assert exc.value.code == 2
    assert transport == []


def test_an_answer_the_terminal_cant_encode_is_printed_escaped(monkeypatch):
    answer = {"text": "café → ☕", "request_id": "id", "cache_status": "miss"}
    monkeypatch.setattr(ask, "urlopen", lambda request, timeout: io.BytesIO(json.dumps(answer).encode()))
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")  # Windows, redirected to a file
    monkeypatch.setattr(ask.sys, "stdout", stdout)

    assert ask.cli(["Hello"]) == 0
    stdout.flush()
    assert json.loads(stdout.buffer.getvalue().decode("cp1252")) == answer


@pytest.mark.parametrize("error", [
    HTTPError("http://localhost/ask", 429, "private prompt", {}, io.BytesIO(b"private answer")),
    URLError("private prompt / private answer"),
    TimeoutError("private prompt / private answer"),
    BadStatusLine("private prompt / private answer"),
])
def test_request_errors_do_not_echo_prompt_or_response(monkeypatch, capsys, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(ask, "urlopen", fail)
    assert ask.cli(["private prompt"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Request failed:" in captured.err
    assert "private prompt" not in captured.err
    assert "private answer" not in captured.err


def test_invalid_json_response_is_reported_without_body(monkeypatch, capsys):
    monkeypatch.setattr(ask, "urlopen", lambda *args, **kwargs: io.BytesIO(b"private answer"))
    assert ask.cli(["hello"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "invalid JSON" in captured.err
    assert "private answer" not in captured.err


@pytest.fixture
def no_http_proxy(monkeypatch):
    """Straight to the test's socket, whatever HTTP proxy is set: urllib reads no_proxy on every
    request, and with a proxy variable in the environment it skips macOS's proxy settings."""
    monkeypatch.setenv("no_proxy", "*")


# A small request fits in the socket buffers, so ask.py times out waiting for the answer.
# They hold a few MB (up to 4 MB each way on macOS), so with 16 MB it times out while
# sending, which urllib raises as a URLError, as it does a timeout while connecting
@pytest.mark.parametrize("prompt_size", [100, 16_000_000])
def test_a_proxy_that_doesnt_answer_in_time_isnt_called_unreachable(monkeypatch, capsys, no_http_proxy, prompt_size):
    # The proxy takes the request and sends nothing back, as when its worker is stuck or
    # the server is paused (Ctrl+Z): the connection waits in the listening socket
    with socket.create_server(("127.0.0.1", 0)) as proxy:
        proxy.settimeout(5)
        monkeypatch.setattr(ask, "BASE", f"http://127.0.0.1:{proxy.getsockname()[1]}")
        monkeypatch.setattr(ask, "ask_timeout", lambda: 0.5)  # 660 s by default
        assert ask.cli(["x" * prompt_size]) == 1
        connection, _ = proxy.accept()
        with connection:
            assert connection.recv(65536).startswith(b"POST /ask HTTP/1.1\r\n")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "Request failed: the proxy didn't answer within 0.5 seconds.\n"


def test_a_proxy_that_isnt_running_is_called_unreachable(monkeypatch, capsys, no_http_proxy):
    with socket.create_server(("127.0.0.1", 0)) as proxy:
        port = proxy.getsockname()[1]
    # Nothing listens on the port now, so the connection is refused at once
    monkeypatch.setattr(ask, "BASE", f"http://127.0.0.1:{port}")
    monkeypatch.setattr(ask, "ask_timeout", lambda: 5)  # not 660 s if something took the port
    assert ask.cli(["private prompt"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "Request failed: could not reach the proxy.\n"


def test_a_proxy_that_doesnt_take_the_connection_in_time_is_called_unreachable(monkeypatch, capsys, no_http_proxy):
    # e.g. one whose listening socket is full. HTTPConnection connects with
    # socket.create_connection, which raises this when the connection times out
    with socket.create_server(("127.0.0.1", 0)) as unused:
        address = unused.getsockname()
    addresses = []

    def time_out(address, *args):
        addresses.append(address)
        raise TimeoutError("timed out")

    monkeypatch.setattr(socket, "create_connection", time_out)
    monkeypatch.setattr(ask, "BASE", f"http://127.0.0.1:{address[1]}")  # refused without the stub
    assert ask.cli(["private prompt"]) == 1
    assert addresses == [address]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "Request failed: could not reach the proxy.\n"


@pytest.mark.parametrize(("argv", "error", "message"), [
    (["Hello"], TimeoutError("timed out"), "the proxy didn't answer within 660 seconds"),
    (["--usage"], TimeoutError("timed out"), "the proxy didn't answer within 10 seconds"),
    (["Hello"], ask.RequestNotRead(), "the proxy didn't answer within 660 seconds"),  # while sending
    (["Hello"], URLError(TimeoutError("timed out")), "could not reach the proxy"),  # while connecting
])
def test_a_timeout_says_how_long_ask_waited_unless_connecting(monkeypatch, capsys, argv, error, message):
    def fail(request, timeout):
        raise error

    monkeypatch.setattr(ask, "urlopen", fail)
    assert ask.cli(argv) == 1
    assert capsys.readouterr().err == f"Request failed: {message}.\n"

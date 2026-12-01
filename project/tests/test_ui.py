"""Check ui.py with Streamlit's headless AppTest (no browser, and no API: calls fail
as if it weren't running).

Run from the project folder:
    uv run --with pytest pytest tests/test_ui.py -v
"""

import ipaddress
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests
from streamlit import config
from streamlit.testing.v1 import AppTest

UI = Path(__file__).parent.parent / "ui.py"


@pytest.fixture
def app(monkeypatch):
    def no_api(*args, **kwargs):  # the Knowledge Hub tab lists the pages on every run
        raise requests.ConnectionError("no API in these tests")

    monkeypatch.setattr(requests, "request", no_api)
    at = AppTest.from_file(str(UI), default_timeout=30)
    at.run()
    return at


def test_the_date_filter_starts_on_today_in_utc(app):
    [box] = [c for c in app.checkbox if c.label == "Filter by date (UTC)"]
    box.check().run()

    since, until = (d.value for d in app.date_input if d.label.startswith(("Since", "Until")))
    # Until is exclusive, so both on the same day would be an empty range
    today = datetime.now(timezone.utc).date()
    assert (since, until) == (today, today + timedelta(days=1))
    assert not app.exception


def test_the_ui_only_listens_on_this_computer(monkeypatch, tmp_path):
    # Read the settings `streamlit run ui.py` uses, without the tester's own
    # ~/.streamlit/config.toml
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "_main_script_path", str(UI))
    monkeypatch.setattr(config, "_config_options", None)
    config.get_config_options(force_reparse=True)

    address = config.get_option("server.address")
    assert address, "unset, Streamlit listens on every network interface"
    assert all(ipaddress.ip_address(info[4][0]).is_loopback for info in socket.getaddrinfo(address, None))

"""Check docker-compose.yml without Docker: Redis has no password, so only this
computer may reach it."""

import ipaddress
from pathlib import Path

import yaml

COMPOSE = Path(__file__).parent.parent / "docker-compose.yml"


def host_ip(port):
    """The host address a published port listens on, "" for every interface."""
    if isinstance(port, dict):  # long syntax
        return port.get("host_ip", "")
    # short syntax: [HOST_IP:][HOST_PORT:]CONTAINER_PORT[/PROTOCOL], an IPv6 address in brackets
    parts = str(port).rsplit(":", 2)
    return parts[0].strip("[]") if len(parts) == 3 else ""


def test_published_ports_are_reachable_from_this_computer_only():
    services = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]
    ports = [port for service in services.values() for port in service.get("ports", [])]
    assert ports  # the server reaches Redis through the published port
    for port in ports:
        address = host_ip(port)
        assert address and ipaddress.ip_address(address).is_loopback, f"other machines can reach {port!r}"

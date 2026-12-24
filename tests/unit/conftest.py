from __future__ import annotations

import socket
from typing import Any

import pytest

LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class NetworkInUnitTestError(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests offline; a test that needs a remote service belongs in `tests/integration`."""
    connect = socket.socket.connect

    def refuse_remote(self: socket.socket, address: Any) -> None:
        if isinstance(address, tuple) and address[0] not in LOCAL_HOSTS:
            msg = f"unit test opened a connection to {address[0]}"
            raise NetworkInUnitTestError(msg)
        connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", refuse_remote)

from __future__ import annotations

from typing import TYPE_CHECKING, Generator

import pytest
from loguru import logger

from demo.backend.src import app as backend
from tests.fixtures.demo.fastapi import FastapiFixtures

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

EMPTY_ROW = [[0, 0]] * 7


def game(game_id: str) -> dict[str, str]:
    return {"X-Game-Id": game_id}


class TestGames(FastapiFixtures):
    @pytest.fixture(autouse=True)
    def _no_games(self) -> Generator[None, None, None]:
        backend._games.clear()
        yield
        backend._games.clear()

    def test_visitors_play_separate_games(self, client: TestClient) -> None:
        played = client.post("/connect_four/play", params={"action": 3}, headers=game("alice")).json()
        assert played["grid"][-1] != EMPTY_ROW

        assert client.get("/connect_four/observe", headers=game("bob")).json()["grid"][-1] == EMPTY_ROW
        assert client.get("/connect_four/observe", headers=game("alice")).json()["grid"] == played["grid"]

    def test_reset_only_resets_the_visitors_own_game(self, client: TestClient) -> None:
        played = client.post("/connect_four/play", params={"action": 3}, headers=game("alice")).json()
        client.get("/connect_four/reset", headers=game("bob"))
        assert client.get("/connect_four/observe", headers=game("alice")).json()["grid"] == played["grid"]

    def test_game_id_is_required(self, client: TestClient) -> None:
        assert client.get("/connect_four/observe").status_code == 422

    def test_oldest_game_is_dropped_past_the_limit(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(backend, "MAX_GAMES", 2)
        warnings: list[str] = []
        sink = logger.add(warnings.append, level="WARNING", format="{message}")
        for game_id in ("alice", "bob", "alice", "carol"):
            client.get("/connect_four/observe", headers=game(game_id))
        logger.remove(sink)
        assert list(backend._games) == ["alice", "carol"]
        assert len(warnings) == 1
        assert "'bob'" in warnings[0]

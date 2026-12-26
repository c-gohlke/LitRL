from __future__ import annotations

from typing import TYPE_CHECKING, Generator

import pytest
import torch
from loguru import logger
from src import app as backend
from src import app_state

from litrl.common.config import get_config
from litrl.common.observation import process_obs
from litrl.model.make import make_model
from litrl.model.sac.agents import SacDeterministicAgent
from litrl.model.sac.masac import MaSac

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

EMPTY_ROW = [[0, 0]] * 7


def game(game_id: str) -> dict[str, str]:
    return {"X-Game-Id": game_id}


class TestGames:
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

    @pytest.mark.parametrize("simulations", [0, -5, 5001, 10**9])
    def test_search_budget_outside_the_allowed_range_is_refused(self, client: TestClient, simulations: int) -> None:
        cpu_config = {"agent_type": "mcts", "simulations": simulations}
        response = client.post("/connect_four/bot_play", json=cpu_config, headers=game("alice"))
        assert response.status_code == 422
        assert client.get("/connect_four/observe", headers=game("alice")).json()["grid"][-1] == EMPTY_ROW

    def test_progress_is_reported_for_a_search_with_the_default_budget(self, client: TestClient) -> None:
        client.post("/connect_four/play", params={"action": 3}, headers=game("alice"))
        assert (
            client.post("/connect_four/bot_play", json={"agent_type": "mcts"}, headers=game("alice")).status_code == 200
        )
        progress = client.get("/connect_four/bot_progress", headers=game("alice"))
        assert progress.status_code == 200
        assert progress.json() >= 0

    def test_sac_opponent_plays_the_published_policy(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        model = make_model(get_config("masac_connect_four"))
        assert isinstance(model, MaSac)
        monkeypatch.setattr(app_state, "best_sac_agent", lambda: SacDeterministicAgent(model.actor))

        client.post("/connect_four/play", params={"action": 3}, headers=game("alice"))
        obs = backend._games["alice"].env.observe("player_1")
        expected = model.actor.greedy_action(process_obs(obs["observation"], torch.device("cpu")), obs["action_mask"])

        played = client.post("/connect_four/bot_play", json={"agent_type": "sac"}, headers=game("alice"))

        assert played.status_code == 200
        assert played.json()["action"] == expected

    def test_game_cannot_be_restarted_or_played_while_the_bot_is_thinking(self, client: TestClient) -> None:
        played = client.post("/connect_four/play", params={"action": 3}, headers=game("alice"))
        thinking = backend._games["alice"].lock
        with thinking:  # as during the bot's search
            assert client.get("/connect_four/reset", headers=game("alice")).status_code == 409
            bot_play = client.post("/connect_four/bot_play", json={"agent_type": "random"}, headers=game("alice"))
            assert bot_play.status_code == 409
            assert client.post("/connect_four/play", params={"action": 3}, headers=game("alice")).status_code == 409
            assert client.get("/connect_four/bot_progress", headers=game("alice")).status_code == 200
        assert client.get("/connect_four/observe", headers=game("alice")).json()["grid"] == played.json()["grid"]
        assert client.get("/connect_four/reset", headers=game("alice")).status_code == 200

    @pytest.mark.parametrize("action", [-1, 7])
    def test_move_outside_the_board_is_refused(self, client: TestClient, action: int) -> None:
        assert client.post("/connect_four/play", params={"action": action}, headers=game("alice")).status_code == 422
        assert client.get("/connect_four/observe", headers=game("alice")).json()["grid"][-1] == EMPTY_ROW

    def test_move_in_a_full_column_is_refused(self, client: TestClient) -> None:
        for _ in range(3):
            played = client.post("/connect_four/play", params={"action": 0}, headers=game("alice"))
            assert played.status_code == 200
            backend._games["alice"].step(0)  # the bot's reply, in the same column
        full = client.get("/connect_four/observe", headers=game("alice")).json()["grid"]
        assert all(row[0] != [0, 0] for row in full)
        refused = client.post("/connect_four/play", params={"action": 0}, headers=game("alice"))
        assert refused.status_code == 422
        assert client.get("/connect_four/observe", headers=game("alice")).json()["grid"] == full

    def test_human_cannot_move_twice_in_a_row(self, client: TestClient) -> None:
        played = client.post("/connect_four/play", params={"action": 3}, headers=game("alice"))
        assert played.status_code == 200
        assert client.post("/connect_four/play", params={"action": 4}, headers=game("alice")).status_code == 409
        assert client.get("/connect_four/observe", headers=game("alice")).json()["grid"] == played.json()["grid"]

    def test_bot_cannot_move_on_the_humans_turn(self, client: TestClient) -> None:
        refused = client.post("/connect_four/bot_play", json={"agent_type": "random"}, headers=game("alice"))
        assert refused.status_code == 409
        assert client.get("/connect_four/observe", headers=game("alice")).json()["grid"][-1] == EMPTY_ROW

        client.post("/connect_four/play", params={"action": 3}, headers=game("alice"))
        bot_played = client.post("/connect_four/bot_play", json={"agent_type": "random"}, headers=game("alice"))
        assert bot_played.status_code == 200
        refused = client.post("/connect_four/bot_play", json={"agent_type": "random"}, headers=game("alice"))
        assert refused.status_code == 409
        assert client.get("/connect_four/observe", headers=game("alice")).json()["grid"] == bot_played.json()["grid"]

    def test_human_and_bot_alternate(self, client: TestClient) -> None:
        for discs in (1, 3, 5):
            played = client.post("/connect_four/play", params={"action": 3}, headers=game("alice"))
            assert played.status_code == 200
            assert sum(map(sum, sum(played.json()["grid"], []))) == discs
            bot_played = client.post("/connect_four/bot_play", json={"agent_type": "random"}, headers=game("alice"))
            assert bot_played.status_code == 200
            assert sum(map(sum, sum(bot_played.json()["grid"], []))) == discs + 1

    def test_human_opens_again_after_a_restart(self, client: TestClient) -> None:
        client.post("/connect_four/play", params={"action": 3}, headers=game("alice"))
        assert client.get("/connect_four/reset", headers=game("alice")).status_code == 200
        refused = client.post("/connect_four/bot_play", json={"agent_type": "random"}, headers=game("alice"))
        assert refused.status_code == 409
        assert client.post("/connect_four/play", params={"action": 3}, headers=game("alice")).status_code == 200

    def test_responses_say_whose_turn_it_is(self, client: TestClient) -> None:
        assert client.get("/connect_four/observe", headers=game("alice")).json()["turn"] == "human"
        played = client.post("/connect_four/play", params={"action": 3}, headers=game("alice"))
        assert played.json()["turn"] == "bot"
        assert client.get("/connect_four/observe", headers=game("alice")).json()["turn"] == "bot"
        bot_played = client.post("/connect_four/bot_play", json={"agent_type": "random"}, headers=game("alice"))
        assert bot_played.json()["turn"] == "human"

        client.post("/connect_four/play", params={"action": 3}, headers=game("alice"))
        assert client.get("/connect_four/reset", headers=game("alice")).json()["turn"] == "human"

    def test_nobody_is_to_move_once_the_game_is_over(self, client: TestClient) -> None:
        for _ in range(3):
            client.post("/connect_four/play", params={"action": 0}, headers=game("alice"))
            backend._games["alice"].step(1)  # the bot's reply, in the next column
        won = client.post("/connect_four/play", params={"action": 0}, headers=game("alice")).json()
        assert won["outcome"] == 1
        assert won["turn"] is None

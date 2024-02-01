from typing import Generator

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from demo.backend.src.app import get_app_state
from demo.backend.src.app_state import AppState
from demo.backend.src.typing import AgentType, CpuConfig, RolloutPolicy
from litrl.env.connect_four import ConnectFour
from tests.fixtures.demo.fastapi import FastapiFixtures
from tests.fixtures.env.connect_four import ConnectFourFixtures


@pytest.fixture()
def app_state() -> Generator[AppState, None, None]:
    state = AppState()
    yield state
    state._instance = None
    state.agent = None


def override_dependency(env: ConnectFour, app_state: AppState) -> AppState:
    app_state.env = env
    return app_state


class TestMCTS(FastapiFixtures, ConnectFourFixtures):
    @pytest.fixture()
    def mcts_cpu_config(self) -> CpuConfig:
        return CpuConfig(
            agent_type=AgentType.MCTS,
            simulations=250,
            rollout_policy=RolloutPolicy.RANDOM,
        )

    @pytest.mark.parametrize(
        ("connect_four", "expected_action"),
        [("board34_p1", 4), ("board34_p0", 3)],
        indirect=["connect_four"],
    )
    def test_winning_play(
        self,
        app: FastAPI,
        mcts_cpu_config: CpuConfig,
        connect_four: ConnectFour,
        expected_action: int,
        app_state: AppState,
    ) -> None:
        client = TestClient(app=app)
        app.dependency_overrides[get_app_state] = lambda: override_dependency(env=connect_four, app_state=app_state)
        response = client.post("connect_four/bot_play", json=mcts_cpu_config.model_dump(mode="json"))
        assert response.status_code == 200
        assert response.json()["action"] == expected_action
        assert response.json()["done"]

    @pytest.mark.parametrize(
        ("connect_four", "winning_action"),
        [("board34_p1", 4), ("board34_p0", 3)],
        indirect=["connect_four"],
    )
    def test_human_winning_play(
        self,
        app: FastAPI,
        connect_four: ConnectFour,
        app_state: AppState,
        winning_action: int,
    ) -> None:
        client = TestClient(app=app)
        app.dependency_overrides[get_app_state] = lambda: override_dependency(env=connect_four, app_state=app_state)
        response = client.post("connect_four/play", params={"action": winning_action})
        assert response.status_code == 200
        assert response.json()["done"]
        assert response.json()["grid"] == connect_four.observe("player_1")["observation"].tolist()
        assert np.count_nonzero(connect_four.board) == np.count_nonzero(response.json()["grid"])

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_full_game(
        self,
        app: FastAPI,
        mcts_cpu_config: CpuConfig,
        connect_four: ConnectFour,
        app_state: AppState,
        seed: int,
    ) -> None:
        mcts_cpu_config.simulations = 5
        client = TestClient(app=app)
        app.dependency_overrides[get_app_state] = lambda: override_dependency(env=connect_four, app_state=app_state)
        done = False
        np_random = np.random.default_rng(seed=seed)
        turns = 0
        # TODO check that grid consistent with environment
        while not done:
            turns += 1
            obs = connect_four.observe(connect_four.agent_selection)
            valid_actions = obs["action_mask"] == 1
            human_action = int(np_random.choice(np.where(valid_actions)[0]))
            response = client.post("connect_four/play", params={"action": human_action})
            assert response.status_code == 200
            done = response.json()["done"]
            assert np.count_nonzero(connect_four.board) == np.count_nonzero(response.json()["grid"])
            assert np.count_nonzero(connect_four.board) == turns

            assert response.json()["grid"] == connect_four.observe("player_1")["observation"].tolist()
            if not done:
                turns += 1
                response = client.post("connect_four/bot_play", json=mcts_cpu_config.model_dump(mode="json"))
                assert response.status_code == 200
                done = response.json()["done"]
                assert np.count_nonzero(connect_four.board) == np.count_nonzero(response.json()["grid"])
                assert np.count_nonzero(connect_four.board) == turns
                assert response.json()["grid"] == connect_four.observe("player_1")["observation"].tolist()

    def test_full_game_illegal(
        self,
        app: FastAPI,
        mcts_cpu_config: CpuConfig,
        connect_four: ConnectFour,
        app_state: AppState,
        seed: int = 2,
    ) -> None:
        mcts_cpu_config.simulations = 5
        client = TestClient(app=app)
        app.dependency_overrides[get_app_state] = lambda: override_dependency(env=connect_four, app_state=app_state)
        done = False
        np_random = np.random.default_rng(seed=seed)
        while not done:
            obs = connect_four.observe(connect_four.agent_selection)
            valid_actions = obs["action_mask"] == 1
            human_action = int(np_random.choice(np.where(valid_actions)[0]))
            response = client.post("connect_four/play", params={"action": human_action})
            assert response.status_code == 200
            done = response.json()["done"]
            assert np.count_nonzero(connect_four.board) == np.count_nonzero(response.json()["grid"])
            assert response.json()["grid"] == connect_four.observe("player_1")["observation"].tolist()
            if not done:
                response = client.post("connect_four/bot_play", json=mcts_cpu_config.model_dump(mode="json"))
                assert response.status_code == 200
                done = response.json()["done"]
                assert np.count_nonzero(connect_four.board) == np.count_nonzero(response.json()["grid"])
                assert response.json()["grid"] == connect_four.observe("player_1")["observation"].tolist()

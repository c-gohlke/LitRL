import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from demo.backend.src.app import get_app_state
from demo.backend.src.app_state import AppState
from demo.backend.src.typing import AgentType, CpuConfig, RolloutPolicy
from fixtures.demo.fastapi import FastapiFixtures
from fixtures.env.connect_four import ConnectFourFixtures
from litrl.env.connect_four import ConnectFour


def override_dependency(env: ConnectFour) -> AppState:
    state = AppState()
    state.env = env
    return state


class TestMCTS(FastapiFixtures, ConnectFourFixtures):
    @pytest.fixture()
    def mcts_config(self) -> CpuConfig:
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
        mcts_config: CpuConfig,
        connect_four: ConnectFour,
        expected_action: int,
    ) -> None:
        client = TestClient(app=app)
        app.dependency_overrides[get_app_state] = lambda: override_dependency(env=connect_four)
        response = client.post("connect_four/bot_play", json=mcts_config.model_dump(mode="json"))
        assert response.status_code == 200
        assert response.json()["action"] == expected_action

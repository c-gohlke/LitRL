from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from demo.backend.src.app_state import AppState
from fixtures.fastapi import FastapiFixtures


class TestFastapiClient(FastapiFixtures):
    def test_app_state_agent(self, initialized_app_state: AppState) -> None:
        assert initialized_app_state.agent is not None
        assert initialized_app_state.agent.get_action(env=initialized_app_state.env) == 0

    def test_request_initializes_app_state(
        self,
        app: FastAPI,
        data: dict[str, Any],
        app_state: AppState,
        initialized_app_state: AppState,
    ) -> None:
        assert app_state.agent is None
        assert app_state.cpu_config is None
        app.dependency_overrides[AppState] = lambda: app_state
        client = TestClient(app=app)
        response = client.post(url="/", json=data)
        assert response.status_code == 200
        assert response.json() == 0
        assert app_state.env.unwrapped.board == initialized_app_state.env.unwrapped.board
        assert app_state.cpu_config == initialized_app_state.cpu_config
        assert isinstance(app_state.agent, type(initialized_app_state.agent))

    def test_random_agent(self, client: TestClient, data: dict[str, Any]) -> None:
        response = client.post(url="/connect_four/bot_play", json=data)
        assert response.status_code == 200
        assert response.json() == 0

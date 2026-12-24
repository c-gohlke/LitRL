from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generator

import pytest
from fastapi.testclient import TestClient
from src.app import create_app
from src.app_state import AppState
from src.typing import AgentType, CpuConfig

if TYPE_CHECKING:
    from fastapi import FastAPI

    from litrl.env.connect_four import Board


class FastapiFixtures:
    @pytest.fixture()
    def app(self) -> FastAPI:
        app: FastAPI = create_app()  # mypy does not follow `src.*`, the backend's own import name
        return app

    @pytest.fixture()
    def client(self, app: FastAPI) -> TestClient:
        return TestClient(app)

    @pytest.fixture()
    def board(
        self,
    ) -> Board:
        return [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 2, 0, 0, 0, 0],
            [0, 0, 1, 2, 0, 0, 0],
            [0, 0, 1, 1, 2, 0, 0],
            [0, 0, 1, 1, 2, 0, 0],
            [0, 0, 1, 1, 2, 0, 0],
        ]

    @pytest.fixture()
    def cpu_config(self) -> CpuConfig:
        return CpuConfig(agent_type=AgentType.RANDOM)

    @pytest.fixture()
    def data(self, board: Board, cpu_config: CpuConfig) -> dict[str, Any]:
        return {"board": board, "cpuConfig": cpu_config.model_dump(mode="json")}

    @pytest.fixture()
    def app_state(self) -> Generator[AppState, None, None]:
        app_state = AppState()
        yield app_state
        app_state.env.reset()

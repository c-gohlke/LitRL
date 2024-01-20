from fastapi.testclient import TestClient
from typing import Generator
from fastapi import FastAPI
from demo.backend.src.app import create_app
from demo.backend.src.typing import CpuConfig
import pytest
from typing import Any
from litrl.common.agent import Agent
from litrl.env.connect_four import Board, flatten_board
from demo.backend.src.typing import AgentType
from demo.backend.src.app_state import AppState

class FastapiFixtures:
    @pytest.fixture()
    def app(self)->FastAPI:
        return create_app()
    
    @pytest.fixture()
    def client(self, app: FastAPI)->TestClient:
        return TestClient(app)
    
    @pytest.fixture()
    def board(self, )->Board:
        return [[0, 0, 0, 0, 0, 0, 0],
                [0, 0, 2, 0, 0, 0, 0],
                [0, 0, 1, 2, 0, 0, 0],
                [0, 0, 1, 1, 2, 0, 0],
                [0, 0, 1, 1, 2, 0, 0],
                [0, 0, 1, 1, 2, 0, 0]]

    @pytest.fixture()
    def cpu_config(self)->CpuConfig:
        return CpuConfig(agent_type=AgentType.RANDOM)

    @pytest.fixture()
    def data(self, board: Board, cpu_config: CpuConfig)->dict[str, Any]:
        return {
            "board": board,
            "cpuConfig": cpu_config.model_dump(mode="json")
        }

    @pytest.fixture()
    def app_state(self)->Generator[AppState, None, None]:
        app_state = AppState()
        yield app_state
        app_state.env.reset()
        
    @pytest.fixture()
    def initialized_app_state(self, board: Board, cpu_config: CpuConfig)->AppState:
        app_state = AppState()
        app_state.set_config(cpu_config=cpu_config)
        app_state.env.board = flatten_board(board)
        assert app_state.cpu_config == cpu_config
        assert isinstance(app_state.agent, Agent)
        return app_state
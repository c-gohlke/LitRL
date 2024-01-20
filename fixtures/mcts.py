from litrl.env.connect_four import Board
from demo.backend.src.typing import AgentType, CpuConfig
import pytest
from typing import Any

class MCTSFixtures: #  TODO usethe  beetter fixturesinenv/connectfour
    @pytest.fixture()
    def mcts_config(self)->CpuConfig:
        return CpuConfig(agent_type=AgentType.MCTS)
    
    @pytest.fixture()
    def board34(self)->Board:
        return [
            [0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0],
            [0,0,0,1,2,0,0],
            [0,0,0,1,2,0,0],
            [0,0,0,1,2,0,0],
        ]
    
    @pytest.fixture()
    def board34_opponent(self)->Board:
        return [
            [0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0],
            [0,0,0,0,0,0,0],
            [0,0,0,1,2,0,0],
            [0,0,0,1,2,0,0],
            [1,0,0,1,2,0,0],
        ]
    
    @pytest.fixture()
    def mcts_data_3(self, board34: Board, mcts_config: CpuConfig)->dict[str,Any]:
        return {
            "board": board34,
            "cpuConfig": mcts_config.model_dump(mode="json")
        }
        
    @pytest.fixture()
    def mcts_data_4(self, board34_opponent: Board, mcts_config: CpuConfig)->dict[str,Any]:
        return {
            "board": board34_opponent,
            "cpuConfig": mcts_config.model_dump(mode="json")
        }
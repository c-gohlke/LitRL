from __future__ import annotations

import enum
from typing import List

from pydantic import BaseModel, Field

from litrl.env.connect_four import Board

ObservationType = List[Board]
MAX_SIMULATIONS = 5000  # the most one search may cost the server; also the top of the frontend's slider


class AgentType(enum.Enum):
    RANDOM = "random"
    MCTS = "mcts"
    SAC = "sac"


class RolloutPolicy(enum.Enum):
    RANDOM = "random"
    SAC = "sac"


class Player(enum.Enum):
    HUMAN = "human"
    BOT = "bot"


class CpuConfig(BaseModel):
    agent_type: AgentType
    simulations: int | None = Field(default=None, ge=1, le=MAX_SIMULATIONS)
    rollout_policy: RolloutPolicy | None = None


class GridResponseType(BaseModel):
    grid: ObservationType
    outcome: float | None  # the visitor's, in [-1, 1] (loss, draw, win); None until the game is over
    turn: Player | None  # who moves next; None once the game is over


class BotResponseType(GridResponseType):
    action: int

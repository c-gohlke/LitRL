from __future__ import annotations

from enum import Enum
from typing import Literal, Union

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass


class OpponentAgent(str, Enum):
    RANDOM = "random"  # plays a legal move at random
    MCTS = "mcts"  # searches with Monte Carlo tree search


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class RandomOpponentSchema:
    agent: Literal[OpponentAgent.RANDOM]


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class MCTSOpponentSchema:
    agent: Literal[OpponentAgent.MCTS]
    simulations: int


OpponentSchema = Union[RandomOpponentSchema, MCTSOpponentSchema]

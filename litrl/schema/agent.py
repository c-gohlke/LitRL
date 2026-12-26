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

    @property
    def name(self) -> str:
        return OpponentAgent.RANDOM.value


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class MCTSOpponentSchema:
    agent: Literal[OpponentAgent.MCTS]
    simulations: int

    @property
    def name(self) -> str:
        return f"{OpponentAgent.MCTS.value}_{self.simulations}"


OpponentSchema = Union[RandomOpponentSchema, MCTSOpponentSchema]

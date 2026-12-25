from __future__ import annotations

from typing import Literal, Union

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class RandomOpponentSchema:
    agent: Literal["random"]


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class MCTSOpponentSchema:
    agent: Literal["mcts"]
    simulations: int


OpponentSchema = Union[RandomOpponentSchema, MCTSOpponentSchema]

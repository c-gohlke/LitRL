from __future__ import annotations

from typing import Any, Optional

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.common.agent import Agent
from litrl.schema.instantiator import InstantiatorClass


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class MCTSConfigSchema:
    simulations: int


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class AgentSchema(InstantiatorClass[Agent[Any, Any]]):
    pass


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class MCTSAgentSchema(InstantiatorClass[Agent[Any, Any]]):
    cfg: Optional[MCTSConfigSchema]  # noqa: UP007

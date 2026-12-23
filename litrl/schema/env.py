from __future__ import annotations

from typing import Generic, Optional, Union

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.env.type_vars import EnvType
from litrl.env.typing import GymId, PettingZooId  # noqa: TCH001
from litrl.schema.agent import AgentSchema, MCTSAgentSchema  # noqa: TCH001
from litrl.schema.instantiator import InstantiatorClass


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class EnvSchema(InstantiatorClass[EnvType], Generic[EnvType]):
    id: Union[PettingZooId, GymId]  # noqa: A003, UP007
    opponent: Optional[Union[AgentSchema, MCTSAgentSchema]] = None  # noqa: UP007
    val: Optional[bool] = None  # noqa: UP007
    render_mode: Optional[str] = None  # noqa: UP007
    render_each_n_episodes: int = 1

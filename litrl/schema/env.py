from __future__ import annotations

from pydantic import ConfigDict, PositiveInt
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.env.typing import GymId, PettingZooId  # noqa: TCH001
from litrl.schema.agent import OpponentSchema  # noqa: TCH001


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class EnvSchema:
    id: GymId | PettingZooId  # noqa: A003
    opponent: OpponentSchema | None  # the other player of a two-player env while training
    val_opponent: OpponentSchema | None  # the other player of a two-player env while validating
    render_each_n_episodes: PositiveInt  # a video is recorded for one validation episode out of this many

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, Generic, Optional, Type, TypeVar

if TYPE_CHECKING:
    from typing_extensions import Self

from typing import Union

from pydantic import ConfigDict, PositiveInt, field_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.env.typing import EnvType, GymId, PettingZooId
from litrl.schema.env import EnvSchema  # noqa: TCH001


class NetworkType(Enum):
    MLP = "mlp"  # dense layers on the flattened observation
    CNN = "cnn"  # convolutions on stacked frames of pixels


@pydantic_dataclass(frozen=True)
class BufferSchema:
    batch_size: int
    max_size: int


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class ModelConfigSchema(Generic[EnvType]):
    seed: int
    env_id: Union[GymId, PettingZooId]  # noqa: UP007
    lr: float
    hidden_size: int
    n_hidden_layers: int
    buffer: BufferSchema
    env_fabric: EnvSchema[EnvType]
    val_env_fabric: EnvSchema[EnvType]
    target_entropy_scale: float
    network: NetworkType
    warm_start_steps: Optional[int] = None  # noqa: UP007
    epsilon: Optional[float] = None  # noqa: UP007
    gamma: Optional[float] = None  # noqa: UP007
    tau: Optional[float] = None  # noqa: UP007

    @field_validator("lr")
    @classmethod
    def validate_lr(cls: Type[Self], lr: float) -> float:  # noqa: UP006
        if lr < 0:
            msg = f"'lr' can't be less than 0, got: {lr}"
            raise ValueError(msg)
        return lr


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class MultiagentConfigSchema(ModelConfigSchema[EnvType]):
    """Config of a model that trains against an opponent it periodically replaces with itself."""

    update_opponent_score: float


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class AlphaGoConfigSchema(ModelConfigSchema[EnvType]):
    """Config of a model that is validated by games of its actor and its critic against fixed opponents."""

    val_games_per_pairing: PositiveInt  # games per validation for each (actor or critic, opponent) pair


ModelConfigSchemaType = TypeVar("ModelConfigSchemaType", bound=ModelConfigSchema[Any])

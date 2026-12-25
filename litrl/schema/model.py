from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, Generic, Optional, Type, TypeVar

if TYPE_CHECKING:
    from typing_extensions import Self

from typing import Union

from pydantic import ConfigDict, PositiveInt, field_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.env.typing import EnvType, GymId, PettingZooId
from litrl.schema.agent import OpponentSchema  # noqa: TCH001


class NetworkType(Enum):
    MLP = "mlp"  # dense layers on the flattened observation
    CNN = "cnn"  # convolutions on stacked frames of pixels


@pydantic_dataclass(frozen=True)
class BufferSchema:
    batch_size: int
    max_size: int


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class ModelConfigSchema(Generic[EnvType]):
    """Config that every model reads."""

    seed: int
    env_id: Union[GymId, PettingZooId]  # noqa: UP007
    lr: float
    hidden_size: int
    n_hidden_layers: int
    buffer: BufferSchema
    opponent: Optional[OpponentSchema]  # noqa: UP007  # the other player of a two-player env while training
    val_opponent: Optional[OpponentSchema]  # noqa: UP007  # the other player of a two-player env while validating
    render_each_n_episodes: PositiveInt  # a video is recorded for one validation episode out of this many
    network: NetworkType
    val_episodes: PositiveInt  # episodes per validation; their mean reward picks the best checkpoint
    warm_start_steps: Optional[int] = None  # noqa: UP007

    @field_validator("lr")
    @classmethod
    def validate_lr(cls: Type[Self], lr: float) -> float:  # noqa: UP006
        if lr < 0:
            msg = f"'lr' can't be less than 0, got: {lr}"
            raise ValueError(msg)
        return lr


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class SacConfigSchema(ModelConfigSchema[EnvType]):
    target_entropy_scale: float
    epsilon: Optional[float] = None  # noqa: UP007
    gamma: Optional[float] = None  # noqa: UP007
    tau: Optional[float] = None  # noqa: UP007


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class MultiagentConfigSchema(SacConfigSchema[EnvType]):
    """Config of a model that trains against an opponent it periodically replaces with itself."""

    update_opponent_score: float


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class AlphaGoConfigSchema(ModelConfigSchema[EnvType]):
    # Path of an MCTS dataset in the HF_DATASET_REPO repository to train on; None generates a dataset.
    dataset: Optional[str]  # noqa: UP007


AnyModelConfigSchema = Union[
    MultiagentConfigSchema[EnvType],
    SacConfigSchema[EnvType],
    AlphaGoConfigSchema[EnvType],
    ModelConfigSchema[EnvType],
]
ModelConfigSchemaType = TypeVar("ModelConfigSchemaType", bound=ModelConfigSchema[Any])

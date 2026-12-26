from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, Generic, List, Optional, Type, TypeVar

if TYPE_CHECKING:
    from typing_extensions import Self

from typing import Union

from pydantic import ConfigDict, PositiveInt, field_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.env.typing import EnvType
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
    lr: float
    hidden_size: int
    n_hidden_layers: int
    buffer: BufferSchema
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
    epsilon: float  # chance of a random action in place of the actor's
    gamma: float  # discount of future rewards
    tau: float  # share of the critic copied into its target after each training step


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class MultiagentConfigSchema(SacConfigSchema[EnvType]):
    """Config of a model that trains against an opponent it periodically replaces with itself."""

    update_opponent_score: float


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class AlphaGoConfigSchema(ModelConfigSchema[EnvType]):
    # Path of an MCTS dataset in the HF_DATASET_REPO repository to train on; None generates a dataset.
    dataset: Optional[str]  # noqa: UP007
    warm_start_steps: PositiveInt  # steps of the generated dataset; not read when `dataset` is set
    # Validation plays every opponent in turn; metrics and videos carry the opponent's name.
    val_opponents: List[OpponentSchema]  # noqa: UP006

    @field_validator("network")
    @classmethod
    def validate_network(cls: Type[Self], network: NetworkType) -> NetworkType:  # noqa: UP006
        if network is not NetworkType.MLP:
            msg = f"AlphaGo only builds an MLP, got network: {network.value}"
            raise ValueError(msg)
        return network

    @field_validator("val_opponents")
    @classmethod
    def validate_val_opponents(
        cls: Type[Self],  # noqa: UP006
        val_opponents: List[OpponentSchema],  # noqa: UP006
    ) -> List[OpponentSchema]:  # noqa: UP006
        names = [opponent.name for opponent in val_opponents]
        if len(set(names)) != len(names):
            msg = f"'val_opponents' name the metrics and videos and must differ, got: {names}"
            raise ValueError(msg)
        return val_opponents


AnyModelConfigSchema = Union[
    MultiagentConfigSchema[EnvType],
    SacConfigSchema[EnvType],
    AlphaGoConfigSchema[EnvType],
    ModelConfigSchema[EnvType],
]
ModelConfigSchemaType = TypeVar("ModelConfigSchemaType", bound=ModelConfigSchema[Any])

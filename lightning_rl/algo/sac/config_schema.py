from typing import Literal
from pydantic import validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

@pydantic_dataclass
class EnvType:
    _target_: str
    id: str
    val: bool | None = None


@pydantic_dataclass
class BufferSchema:
    batch_size: int
    max_size: int


@pydantic_dataclass()
class ModelConfigSchema:
    seed: int
    lr: float
    gamma: float
    warm_start_steps: float
    hidden_size: int
    n_hidden_layers: int
    buffer: BufferSchema
    env: EnvType
    val_env: EnvType
    epsilon: float
    target_entropy: float
    tau: float

    @validator("warm_start_steps")
    def validate_warm_start_steps(cls, warm_start_steps: float) -> int:
        if not isinstance(warm_start_steps, int):
            raise ValueError(warm_start_steps)
        return int(warm_start_steps)

    @validator("lr")
    def validate_lr(cls, lr: float) -> float:
        if lr < 0:
            raise ValueError(f"'lr' can't be less than 0, got: {lr}")
        return lr


@pydantic_dataclass
class ModelSchema:
    _target_: str
    cfg: ModelConfigSchema


@pydantic_dataclass
class TrainerSchema:
    log_every_n_steps: int
    max_epochs: int


@pydantic_dataclass
class SACConfigSchema:
    model: ModelSchema
    trainer: TrainerSchema
    tags: dict[str, str]

from enum import Enum
from typing import Literal

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass


class CheckpointMode(Enum):
    MIN = "min"  # the checkpoint with the lowest monitored value is the best
    MAX = "max"  # the checkpoint with the highest monitored value is the best


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class CallbackSchema:
    """Settings of a `HuggingfaceCallback`."""

    mode: CheckpointMode
    monitor: Literal["val_reward"]

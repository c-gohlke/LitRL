from typing import Literal

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class CallbackSchema:
    """Settings of a `HuggingfaceCallback`."""

    mode: Literal["min", "max"]
    monitor: Literal["val_reward"]

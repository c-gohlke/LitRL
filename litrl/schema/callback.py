from typing import Literal

from lightning.pytorch.callbacks import Callback as LightningCallback
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.schema.instantiator import InstantiatorClass


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class CallbackSchema(InstantiatorClass[LightningCallback]):
    _target_: str
    mode: Literal["min", "max"] = "max"
    monitor: str = "val_reward"

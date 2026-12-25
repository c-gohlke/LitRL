from __future__ import annotations

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LoggerSchema:
    """Settings of the `LitRLLogger`."""

    log_model: bool
    save_dir: str = "./temp/mlruns"

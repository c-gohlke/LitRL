from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ConfigDict, field_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

if TYPE_CHECKING:
    from typing_extensions import Self


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LoggerSchema:
    """Settings of the `LitRLLogger`."""

    log_model: bool
    save_dir: str

    @field_validator("save_dir")
    @classmethod
    def expand_home(cls: type[Self], save_dir: str) -> str:
        return str(Path(save_dir).expanduser()) if save_dir.startswith("~") else save_dir

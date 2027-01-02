from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import ConfigDict, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt, model_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.env.typing import GymId

if TYPE_CHECKING:
    from typing_extensions import Self


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class GeneratorSchema:
    name: str
    min_output: PositiveFloat  # MW, the least the generator produces while it runs
    max_output: PositiveFloat  # MW
    marginal_cost: NonNegativeFloat  # $/MWh
    no_load_cost: NonNegativeFloat  # $ per hour on
    startup_cost: NonNegativeFloat  # $
    min_up: PositiveInt  # hours the generator stays on once started
    min_down: PositiveInt  # hours the generator stays off once stopped


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class LineSchema:
    sender: NonNegativeInt  # the bus a positive flow leaves; bus i holds generator i
    receiver: NonNegativeInt  # the bus a positive flow reaches; a negative flow goes from here to the sender
    capacity: PositiveFloat  # MW the line carries in either direction


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class UnitCommitmentEnvSchema:
    id: Literal[GymId.UNIT_COMMITMENT]  # noqa: A003
    n_buses: PositiveInt
    generators: list[GeneratorSchema]  # one per bus: generator i sits at bus i
    lines: list[LineSchema]
    scenarios: str  # parquet file next to the config with the demand of each day the env plays

    @model_validator(mode="after")
    def validate_buses(self) -> Self:
        if len(self.generators) != self.n_buses:
            msg = f"'generators' needs one entry per bus, got {len(self.generators)} for {self.n_buses} buses"
            raise ValueError(msg)
        for line in self.lines:
            if max(line.sender, line.receiver) >= self.n_buses:
                msg = f"A line joins buses {line.sender} and {line.receiver}, but there are {self.n_buses} buses"
                raise ValueError(msg)
        return self

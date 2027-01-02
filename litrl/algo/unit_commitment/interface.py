from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from pydantic import ConfigDict, model_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.env.unit_commitment import HORIZON, IMBALANCE_COST

if TYPE_CHECKING:
    from typing_extensions import Self

    from litrl.algo.unit_commitment.objective import Costs
    from litrl.env.unit_commitment import UnitCommitment


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Network:
    """How much power the lines carry between the buses.

    Each bus has one generator, in the order of the generators, and its own demand. A bus that only demands or
    passes power on has nan as the maximum output of its generator.
    """

    capacity: npt.NDArray[np.float64]  # (buses, buses), MW the row bus can send to the column bus

    @model_validator(mode="after")
    def validate_shape(self) -> Self:
        if self.capacity.shape != (self.n_buses, self.n_buses):
            msg = f"'capacity' needs one row and one column per bus, got shape {self.capacity.shape}"
            raise ValueError(msg)
        return self

    @property
    def n_buses(self) -> int:
        return len(self.capacity)

    @property
    def senders(self) -> npt.NDArray[np.intp]:
        """The bus each line sends from. A pair of buses that exchange both ways has one line per direction."""
        return np.nonzero(self.capacity)[0]

    @property
    def receivers(self) -> npt.NDArray[np.intp]:
        """The bus each line sends to, in the order of `senders`."""
        return np.nonzero(self.capacity)[1]

    @property
    def n_lines(self) -> int:
        return len(self.senders)


@dataclass(frozen=True)
class UnitCommitmentInput:
    """The hours to plan and the generators to plan them with. Per-generator arrays have one entry per generator."""

    demand: npt.NDArray[np.float64]  # (hours, buses), MW
    hours_since_switch: npt.NDArray[np.int64]  # before the first hour: positive while on, negative while off
    min_output: npt.NDArray[np.float64]  # MW
    max_output: npt.NDArray[np.float64]  # MW, nan where there is no generator: it stays off
    marginal_cost: npt.NDArray[np.float64]  # $/MWh
    no_load_cost: npt.NDArray[np.float64]  # $ per hour on
    startup_cost: npt.NDArray[np.float64]  # $
    min_up: npt.NDArray[np.int64]  # hours
    min_down: npt.NDArray[np.int64]  # hours
    imbalance_cost: float  # $/MWh that a bus has above or below its demand
    network: Network

    @property
    def horizon(self) -> int:
        return len(self.demand)

    @property
    def n_generators(self) -> int:
        return len(self.min_output)

    @property
    def has_generator(self) -> npt.NDArray[np.bool_]:
        return ~np.isnan(self.max_output)

    @property
    def running(self) -> npt.NDArray[np.bool_]:
        """Which generators are on before the first hour."""
        return self.hours_since_switch > 0

    @classmethod
    def from_env(cls: type[Self], env: UnitCommitment) -> Self:
        """Read the hours of the day that are left to play."""
        capacity = np.zeros((env.n_buses, env.n_buses))
        for sender, receiver, line_capacity in zip(env.senders, env.receivers, env.line_capacity, strict=True):
            capacity[sender, receiver] = capacity[receiver, sender] = line_capacity
        return cls(
            demand=env.demand[env.hour : HORIZON],
            hours_since_switch=env.hours_since_switch,
            min_output=env.min_output,
            max_output=env.max_output,
            marginal_cost=env.marginal_cost,
            no_load_cost=env.no_load_cost,
            startup_cost=env.startup_cost,
            min_up=env.min_up,
            min_down=env.min_down,
            imbalance_cost=IMBALANCE_COST,
            network=Network(capacity=capacity),
        )


@dataclass(frozen=True)
class Results:
    commitment: npt.NDArray[np.bool_]  # (hours, generators), whether the generator is on
    output: npt.NDArray[np.float64]  # (hours, generators), MW
    imbalance: npt.NDArray[np.float64]  # (hours, buses), MW a bus has above (positive) or below its demand
    # (hours, buses, buses), MW the row bus sends to the column bus, net of what comes back
    line_flow: npt.NDArray[np.float64]
    # (hours, buses), $/MWh, what one more MW demanded costs while the generators stay on or off as planned
    marginal_cost: npt.NDArray[np.float64]
    costs: Costs
    objective_value: float  # $

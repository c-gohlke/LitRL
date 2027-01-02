from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

if TYPE_CHECKING:
    from typing_extensions import Self

    from litrl.algo.unit_commitment.interface import UnitCommitmentInput


@dataclass
class Variables:
    # The on/off decisions are constants once a plan has made them.
    commitment: cp.Variable | cp.Constant  # whether the generator is on
    startup: cp.Variable | cp.Constant  # whether the generator switches on at the start of the hour
    shutdown: cp.Variable | cp.Constant  # whether the generator switches off at the start of the hour
    output: cp.Variable  # MW
    # (hours, buses), MW. The imbalance of a bus is what it has above its demand (surplus) or below it (shortage).
    surplus: cp.Variable
    shortage: cp.Variable
    line_flow: cp.Variable  # (hours, lines), MW on each line of the network

    @classmethod
    def from_unit_commitment_input(cls: type[Self], unit_commitment_input: UnitCommitmentInput) -> Self:
        shape = (unit_commitment_input.horizon, unit_commitment_input.n_generators)
        horizon, network = unit_commitment_input.horizon, unit_commitment_input.network
        return cls(
            commitment=cp.Variable(shape, boolean=True, name="commitment"),
            startup=cp.Variable(shape, boolean=True, name="startup"),
            shutdown=cp.Variable(shape, boolean=True, name="shutdown"),
            output=cp.Variable(shape, nonneg=True, name="output"),
            surplus=cp.Variable((horizon, network.n_buses), nonneg=True, name="surplus"),
            shortage=cp.Variable((horizon, network.n_buses), nonneg=True, name="shortage"),
            line_flow=cp.Variable((horizon, network.n_lines), nonneg=True, name="line_flow"),
        )

    @classmethod
    def relaxed(cls: type[Self], unit_commitment_input: UnitCommitmentInput) -> Self:
        """Make the variables with on/off decisions that can take any value between 0 and 1."""
        shape = (unit_commitment_input.horizon, unit_commitment_input.n_generators)
        return replace(
            cls.from_unit_commitment_input(unit_commitment_input),
            commitment=cp.Variable(shape, bounds=[0, 1], name="commitment"),
            startup=cp.Variable(shape, bounds=[0, 1], name="startup"),
            shutdown=cp.Variable(shape, bounds=[0, 1], name="shutdown"),
        )

    @classmethod
    def as_planned(cls: type[Self], unit_commitment_input: UnitCommitmentInput, plan: Self) -> Self:
        """Make the variables that are left to decide once the generators are on or off as in the solved `plan`."""
        return replace(
            cls.from_unit_commitment_input(unit_commitment_input),
            commitment=cp.Constant(np.round(plan.commitment.value)),
            startup=cp.Constant(np.round(plan.startup.value)),
            shutdown=cp.Constant(np.round(plan.shutdown.value)),
        )

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

if TYPE_CHECKING:
    from typing_extensions import Self

    from litrl.algo.unit_commitment.interface import UnitCommitmentInput
    from litrl.algo.unit_commitment.variables import Variables


@dataclass
class Costs:
    """The cost of the plan in $, by component. Once the plan is solved, `value` of a component is what it costs."""

    fuel: cp.Expression  # (hours, generators), a fixed part per hour on and a part per MWh produced
    startup: cp.Expression  # (hours, generators)
    imbalance: cp.Expression  # (hours, buses)

    @classmethod
    def from_variables(cls: type[Self], variables: Variables, unit_commitment_input: UnitCommitmentInput) -> Self:
        return cls(
            fuel=cp.multiply(variables.commitment, unit_commitment_input.no_load_cost[np.newaxis, :])
            + cp.multiply(variables.output, unit_commitment_input.marginal_cost[np.newaxis, :]),
            startup=cp.multiply(variables.startup, unit_commitment_input.startup_cost[np.newaxis, :]),
            imbalance=unit_commitment_input.imbalance_cost * (variables.surplus + variables.shortage),
        )

    def minimize(self) -> cp.Minimize:
        return cp.Minimize(cp.sum(self.fuel) + cp.sum(self.startup) + cp.sum(self.imbalance))

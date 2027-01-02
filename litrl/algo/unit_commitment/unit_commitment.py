from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np
import scipy.sparse as sp

from litrl.algo.unit_commitment.interface import Results, UnitCommitmentInput
from litrl.algo.unit_commitment.objective import Costs
from litrl.algo.unit_commitment.variables import Variables

if TYPE_CHECKING:
    import numpy.typing as npt
    from typing_extensions import Self


def _trailing_window(horizon: int, length: int) -> npt.NDArray[np.float64]:
    """Matrix that sums, for each hour, the `length` hours that end with it."""
    hours = np.arange(horizon)
    hours_before = hours[:, np.newaxis] - hours[np.newaxis, :]
    return ((hours_before >= 0) & (hours_before < length)).astype(np.float64)


class UnitCommitmentMILP:
    """Plan which generators run and how much they produce, as a mixed-integer linear program."""

    @staticmethod
    def _output_range(variables: Variables, unit_commitment_input: UnitCommitmentInput) -> list[cp.Constraint]:
        max_output = np.nan_to_num(unit_commitment_input.max_output)
        return [
            variables.output >= cp.multiply(variables.commitment, unit_commitment_input.min_output[np.newaxis, :]),
            variables.output <= cp.multiply(variables.commitment, max_output[np.newaxis, :]),
        ]

    @staticmethod
    def _no_generator(variables: Variables, unit_commitment_input: UnitCommitmentInput) -> cp.Constraint:
        return cp.multiply(variables.commitment, ~unit_commitment_input.has_generator[np.newaxis, :]) == 0

    @staticmethod
    def _network(variables: Variables, unit_commitment_input: UnitCommitmentInput) -> dict[str, cp.Constraint]:
        """Balance the demand of each bus with what is produced there and what the lines bring."""
        demand, network, line_flow = unit_commitment_input.demand, unit_commitment_input.network, variables.line_flow
        lines = np.arange(network.n_lines)
        # One row per line: +1 at the bus it leaves, -1 at the bus it reaches.
        incidence = np.zeros((network.n_lines, network.n_buses))
        incidence[lines, network.senders] = 1
        incidence[lines, network.receivers] = -1
        leaving = line_flow @ sp.csr_matrix(incidence)  # (hours, buses)
        return {
            "imbalance": variables.surplus - variables.shortage == variables.output - leaving - demand,
            "shortage_within_demand": variables.shortage <= demand,
            "line_capacity": line_flow <= network.capacity[network.senders, network.receivers][np.newaxis, :],
        }

    @staticmethod
    def _transition_function(variables: Variables, unit_commitment_input: UnitCommitmentInput) -> list[cp.Constraint]:
        return [
            variables.commitment[0] - unit_commitment_input.running == variables.startup[0] - variables.shutdown[0],
            variables.commitment[1:] - variables.commitment[:-1] == variables.startup[1:] - variables.shutdown[1:],
        ]

    @staticmethod
    def _initial_state(variables: Variables, unit_commitment_input: UnitCommitmentInput) -> cp.Constraint:
        """Keep a generator that switched before the first hour as it is until its minimum time has passed."""
        minimum_hours = np.where(
            unit_commitment_input.running,
            unit_commitment_input.min_up,
            unit_commitment_input.min_down,
        )
        hours_left = minimum_hours - np.abs(unit_commitment_input.hours_since_switch)
        held = np.arange(unit_commitment_input.horizon)[:, np.newaxis] < hours_left[np.newaxis, :]
        return cp.multiply(variables.commitment, held) == held * unit_commitment_input.running[np.newaxis, :]

    @staticmethod
    def _minimum_up_time(variables: Variables, unit_commitment_input: UnitCommitmentInput) -> list[cp.Constraint]:
        return [
            _trailing_window(unit_commitment_input.horizon, min_up) @ variables.startup[:, generator]
            <= variables.commitment[:, generator]
            for generator, min_up in enumerate(unit_commitment_input.min_up)
        ]

    @staticmethod
    def _minimum_down_time(variables: Variables, unit_commitment_input: UnitCommitmentInput) -> list[cp.Constraint]:
        return [
            _trailing_window(unit_commitment_input.horizon, min_down) @ variables.shutdown[:, generator]
            <= 1 - variables.commitment[:, generator]
            for generator, min_down in enumerate(unit_commitment_input.min_down)
        ]

    @classmethod
    def _get_constraints(
        cls: type[Self],
        variables: Variables,
        unit_commitment_input: UnitCommitmentInput,
    ) -> dict[str, cp.Constraint]:
        minimum_output, maximum_output = cls._output_range(variables, unit_commitment_input)
        initial_transition, transition_function = cls._transition_function(variables, unit_commitment_input)
        constraints: dict[str, cp.Constraint] = {
            "minimum_output": minimum_output,
            "maximum_output": maximum_output,
            "no_generator": cls._no_generator(variables, unit_commitment_input),
            "initial_transition": initial_transition,
            "transition_function": transition_function,
            "initial_state": cls._initial_state(variables, unit_commitment_input),
        }
        constraints.update(cls._network(variables, unit_commitment_input))
        for generator, constraint in enumerate(cls._minimum_up_time(variables, unit_commitment_input)):
            constraints[f"minimum_up_time_{generator}"] = constraint
        for generator, constraint in enumerate(cls._minimum_down_time(variables, unit_commitment_input)):
            constraints[f"minimum_down_time_{generator}"] = constraint
        return constraints

    @classmethod
    def _marginal_cost(
        cls: type[Self],
        plan: Variables,
        unit_commitment_input: UnitCommitmentInput,
    ) -> npt.NDArray[np.float64]:
        """Price the demand in the linear program that is left once the generators are on or off as in `plan`."""
        variables = Variables.as_planned(unit_commitment_input, plan)
        constraints = cls._get_constraints(variables, unit_commitment_input)
        costs = Costs.from_variables(variables, unit_commitment_input)
        cp.Problem(costs.minimize(), constraints=list(constraints.values())).solve(solver=cp.HIGHS)
        # One more MW demanded can also be a shortage, which the limit on the shortage prices separately.
        marginal_cost: npt.NDArray[np.float64] = (
            constraints["imbalance"].dual_value - constraints["shortage_within_demand"].dual_value
        )
        return marginal_cost

    @staticmethod
    def _flow_between_buses(
        variables: Variables,
        unit_commitment_input: UnitCommitmentInput,
    ) -> npt.NDArray[np.float64]:
        """Lay the flow of each line out as (hours, buses, buses), net of what comes back."""
        network = unit_commitment_input.network
        flow = np.zeros((unit_commitment_input.horizon, network.n_buses, network.n_buses))
        flow[:, network.senders, network.receivers] = variables.line_flow.value
        return flow - flow.transpose(0, 2, 1)

    @classmethod
    def _solve(
        cls: type[Self],
        variables: Variables,
        unit_commitment_input: UnitCommitmentInput,
        settled: list[cp.Constraint],
    ) -> Results:
        """Solve for `variables` under the constraints of the problem and the decisions that are `settled`."""
        constraints = cls._get_constraints(variables, unit_commitment_input)
        costs = Costs.from_variables(variables, unit_commitment_input)
        problem = cp.Problem(costs.minimize(), constraints=[*constraints.values(), *settled])
        objective_value = problem.solve(solver=cp.HIGHS)
        return Results(
            commitment=variables.commitment.value > 0.5,  # noqa: PLR2004  # the solver returns 0 or 1 up to a tolerance
            output=variables.output.value,
            imbalance=variables.surplus.value - variables.shortage.value,
            line_flow=cls._flow_between_buses(variables, unit_commitment_input),
            marginal_cost=cls._marginal_cost(variables, unit_commitment_input),
            costs=costs,
            objective_value=objective_value,
        )

    @classmethod
    def optimize(cls: type[Self], unit_commitment_input: UnitCommitmentInput) -> Results:
        return cls._solve(Variables.from_unit_commitment_input(unit_commitment_input), unit_commitment_input, [])

    @classmethod
    def optimize_relax_and_fix(
        cls: type[Self],
        unit_commitment_input: UnitCommitmentInput,
        tolerance: float,
    ) -> Results:
        """Plan in two solves, for a plan close to the cheapest in a fraction of the time.

        The first solve lets every on/off decision take any value between 0 and 1. The decisions it puts within
        `tolerance` of 0 or 1 are kept, and the second solve decides the others as a mixed-integer program.
        """
        relaxed = Variables.relaxed(unit_commitment_input)
        constraints = cls._get_constraints(relaxed, unit_commitment_input)
        costs = Costs.from_variables(relaxed, unit_commitment_input)
        cp.Problem(costs.minimize(), constraints=list(constraints.values())).solve(solver=cp.HIGHS)
        decided = (relaxed.commitment.value <= tolerance) | (relaxed.commitment.value >= 1 - tolerance)
        variables = Variables.from_unit_commitment_input(unit_commitment_input)
        kept = cp.multiply(variables.commitment, decided) == decided * np.round(relaxed.commitment.value)
        return cls._solve(variables, unit_commitment_input, [kept])

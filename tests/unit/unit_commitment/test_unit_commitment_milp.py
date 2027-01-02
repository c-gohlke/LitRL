from collections.abc import Sequence

import numpy as np
import pytest
from pydantic import ValidationError

from litrl.algo.unit_commitment.agent import MILPAgent
from litrl.algo.unit_commitment.figure import network_figure
from litrl.algo.unit_commitment.interface import Network, UnitCommitmentInput
from litrl.algo.unit_commitment.unit_commitment import UnitCommitmentMILP
from litrl.env.make import make
from litrl.env.typing import GymId
from litrl.env.unit_commitment import HORIZON

# Two buses joined by a line that carries more than both generators produce.
AMPLE_LINE = Network(capacity=np.array([[0.0, 1000.0], [1000.0, 0.0]]))


def two_generators(
    demand: Sequence[Sequence[float]],
    hours_since_switch: list[int],
    network: Network,
    buses_without_generator: int = 0,
) -> UnitCommitmentInput:
    """Build a cheap generator that is slow to switch and an expensive one that switches every hour.

    Each has its own bus, and each bus without a generator comes after them. `demand` is per hour and bus.
    """
    return UnitCommitmentInput(
        demand=np.array(demand),
        hours_since_switch=np.array(hours_since_switch + [-1] * buses_without_generator),
        min_output=np.array([50.0, 10.0] + [0.0] * buses_without_generator),
        max_output=np.array([100.0, 50.0] + [np.nan] * buses_without_generator),
        marginal_cost=np.array([10.0, 50.0] + [0.0] * buses_without_generator),
        no_load_cost=np.array([100.0, 20.0] + [0.0] * buses_without_generator),
        startup_cost=np.array([1000.0, 30.0] + [0.0] * buses_without_generator),
        min_up=np.array([3, 1] + [1] * buses_without_generator),
        min_down=np.array([2, 1] + [1] * buses_without_generator),
        imbalance_cost=1000.0,
        network=network,
    )


def test_plan_balances_the_demand_at_the_lowest_cost() -> None:
    results = UnitCommitmentMILP.optimize(
        two_generators(demand=[[100, 0], [120, 0], [50, 0]], hours_since_switch=[-2, -1], network=AMPLE_LINE)
    )

    # The cheap generator runs all three hours and produces at least 50 MW; the other one covers the 20 MW above
    # its capacity in the second hour.
    assert results.commitment.tolist() == [[True, False], [True, True], [True, False]]
    assert results.output == pytest.approx(np.array([[100, 0], [100, 20], [50, 0]]))
    # In the third hour the cheap generator still runs, and its 50 MW are 20 MW more than is demanded.
    assert results.imbalance.sum(axis=1) == pytest.approx(np.array([0, 0, 20]))
    assert results.costs.fuel.value == pytest.approx(np.array([[1100, 0], [1100, 1020], [600, 0]]))
    assert results.costs.startup.value == pytest.approx(np.array([[1000, 0], [0, 30], [0, 0]]))
    assert results.costs.imbalance.value.sum(axis=1) == pytest.approx(np.array([0, 0, 20_000]))
    # In the second hour one more MW comes from the expensive generator; in the third it takes 1 MW off the surplus.
    assert results.marginal_cost[1:] == pytest.approx(np.array([[50, 50], [-1000, -1000]]))
    assert results.objective_value == pytest.approx(4850 + 20_000)


def test_demand_stays_unserved_when_serving_it_costs_more() -> None:
    results = UnitCommitmentMILP.optimize(
        two_generators(demand=[[10, 0]], hours_since_switch=[-2, -1], network=AMPLE_LINE)
    )

    # Starting the small generator for its 10 MW costs 30 + 20 + 50 * 10, a shortage of 10 MW costs 10,000.
    assert results.commitment.tolist() == [[False, True]]
    assert results.objective_value == pytest.approx(30 + 20 + 50 * 10)

    results = UnitCommitmentMILP.optimize(
        two_generators(demand=[[0.1, 0]], hours_since_switch=[-2, -1], network=AMPLE_LINE)
    )
    assert not results.commitment.any()
    assert results.imbalance == pytest.approx(np.array([[-0.1, 0]]))
    assert results.objective_value == pytest.approx(100)


def test_generator_that_just_started_stays_on_for_its_minimum_up_time() -> None:
    results = UnitCommitmentMILP.optimize(
        two_generators(demand=[[0, 0]] * 3, hours_since_switch=[1, -1], network=AMPLE_LINE)
    )

    # On for one hour out of three, the slow generator runs two more hours although nothing is demanded.
    assert results.commitment[:, 0].tolist() == [True, True, False]


def test_generator_that_just_stopped_stays_off_for_its_minimum_down_time() -> None:
    results = UnitCommitmentMILP.optimize(
        two_generators(demand=[[100, 0]] * 4, hours_since_switch=[-1, -1], network=AMPLE_LINE)
    )

    assert results.commitment[:, 0].tolist() == [False, True, True, True]
    assert results.commitment[0, 1]


def test_minimum_times_hold_within_the_plan() -> None:
    # Demand only in the first and last hour: the slow generator cannot stop for a single hour in between.
    results = UnitCommitmentMILP.optimize(
        two_generators(demand=[[100, 0], [0, 0], [100, 0]], hours_since_switch=[3, -1], network=AMPLE_LINE)
    )

    assert results.commitment[:, 0].tolist() == [True, True, True]


def test_network_rejects_a_capacity_that_is_not_square() -> None:
    with pytest.raises(ValidationError, match="one row and one column per bus"):
        Network(capacity=np.array([[0.0, 60.0, 0.0], [60.0, 0.0, 0.0]]))


def test_line_at_capacity_moves_production_behind_it() -> None:
    # The cheap generator at bus 0, the expensive one and the demand at bus 1, one line of 60 MW between them.
    network = Network(capacity=np.array([[0.0, 60.0], [60.0, 0.0]]))
    results = UnitCommitmentMILP.optimize(
        two_generators(demand=[[0, 100]], hours_since_switch=[-2, -1], network=network)
    )

    assert results.output == pytest.approx(np.array([[60, 40]]))
    assert results.line_flow == pytest.approx(np.array([[[0, 60], [-60, 0]]]))
    assert results.imbalance == pytest.approx(np.zeros((1, 2)))
    # Behind the full line, one more MW comes from the expensive generator.
    assert results.marginal_cost == pytest.approx(np.array([[10, 50]]))
    assert results.objective_value == pytest.approx((1000 + 100 + 60 * 10) + (30 + 20 + 40 * 50))


def test_power_takes_every_path_to_the_demand() -> None:
    # The cheap generator at bus 0, the expensive one and the demand at bus 1, nothing at bus 2. The direct line
    # carries 40 MW and the detour over bus 2 another 30 MW.
    network = Network(capacity=np.array([[0.0, 40.0, 30.0], [40.0, 0.0, 30.0], [30.0, 30.0, 0.0]]))
    results = UnitCommitmentMILP.optimize(
        two_generators(demand=[[0, 90, 0]], hours_since_switch=[-2, -1], network=network, buses_without_generator=1),
    )

    assert results.output == pytest.approx(np.array([[70, 20, 0]]))
    assert results.commitment.tolist() == [[True, True, False]]
    assert results.line_flow == pytest.approx(np.array([[[0, 40, 30], [-40, 0, -30], [-30, 30, 0]]]))


def test_bus_behind_a_full_line_is_short() -> None:
    # Of the 120 MW demanded at bus 1, the line brings 60 MW and the generator there produces its 50 MW.
    network = Network(capacity=np.array([[0.0, 60.0], [60.0, 0.0]]))
    results = UnitCommitmentMILP.optimize(
        two_generators(demand=[[0, 120]], hours_since_switch=[-2, -1], network=network)
    )

    assert results.imbalance == pytest.approx(np.array([[0, -10]]))
    assert results.costs.imbalance.value == pytest.approx(np.array([[0, 10_000]]))
    assert results.marginal_cost == pytest.approx(np.array([[10, 1000]]))


def test_relax_and_fix_finds_the_plan_of_the_full_solve() -> None:
    unit_commitment_input = two_generators(
        demand=[[100, 0], [120, 0], [50, 0]], hours_since_switch=[-2, -1], network=AMPLE_LINE
    )

    results = UnitCommitmentMILP.optimize_relax_and_fix(unit_commitment_input, tolerance=0.01)

    assert results.commitment.tolist() == [[True, False], [True, True], [True, False]]
    assert results.objective_value == pytest.approx(4850)


def test_relax_and_fix_keeps_a_decision_the_relaxed_solve_gets_wrong() -> None:
    unit_commitment_input = two_generators(demand=[[1, 0]], hours_since_switch=[-2, -1], network=AMPLE_LINE)

    results = UnitCommitmentMILP.optimize_relax_and_fix(unit_commitment_input, tolerance=0.001)

    # Relaxed, a hundredth of the large generator serves the 1 MW and the small one stays off. Kept off, it leaves
    # the choice between starting the large generator and losing the load, although starting the small one costs 550.
    assert not results.commitment.any()
    assert results.objective_value == pytest.approx(1000)


def test_network_figure_labels_the_buses_and_the_line() -> None:
    network = Network(capacity=np.array([[0.0, 60.0], [60.0, 0.0]]))
    unit_commitment_input = two_generators(demand=[[0, 120]], hours_since_switch=[-2, -1], network=network)
    results = UnitCommitmentMILP.optimize(unit_commitment_input)

    figure = network_figure(unit_commitment_input, results, hour=0)

    texts = [annotation.text for annotation in figure.layout.annotations if annotation.text]
    assert texts == [
        "60 / 60 MW",
        "<b>Bus 0</b><br>produces 60 MW<br>demands 0 MW",
        "<b>Bus 1</b><br>produces 50 MW<br>demands 120 MW<br>imbalance -10 MW",
    ]
    assert [list(trace.text) for trace in figure.data if trace.mode == "markers+text"] == [["10", "1000"]]
    assert figure.layout.title.text == "Hour 0"


def test_agent_plays_the_day_at_the_cost_of_its_first_plan() -> None:
    env = make(GymId.UNIT_COMMITMENT, val=False)
    env.reset(seed=7)
    planned = UnitCommitmentMILP.optimize(UnitCommitmentInput.from_env(env.unwrapped))
    agent = MILPAgent()

    costs = []
    terminated = False
    while not terminated:
        _, _, terminated, _, info = env.step(agent.get_action(env))
        costs.append(info["cost"])

    assert len(costs) == HORIZON
    assert sum(costs) == pytest.approx(planned.objective_value, rel=1e-4)

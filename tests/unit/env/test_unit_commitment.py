import subprocess  # nosec B404  # a fresh interpreter is the only way to see what an import loads
import sys

import kaleido
import numpy as np
import numpy.typing as npt
import pytest

from litrl.common.config import get_unit_commitment_config
from litrl.env.make import make
from litrl.env.typing import GymId
from litrl.env.unit_commitment import HORIZON, REWARD_SCALE, UnitCommitment
from litrl.schema.unit_commitment import GeneratorSchema, LineSchema, UnitCommitmentEnvSchema


def outputs(
    baseload: float,
    mid_merit: float,
    peaker: float,
    to_mid_merit: float = 0,
    to_peaker: float = 0,
) -> npt.NDArray[np.float32]:
    """Build an action: the output of each generator, then the flow of each of `LINES`."""
    return np.array([baseload, mid_merit, peaker, to_mid_merit, to_peaker], dtype=np.float32)


GENERATORS = [
    GeneratorSchema(
        name="Baseload",
        min_output=150,
        max_output=300,
        marginal_cost=20,
        no_load_cost=500,
        startup_cost=5000,
        min_up=6,
        min_down=4,
    ),
    GeneratorSchema(
        name="Mid-merit",
        min_output=80,
        max_output=200,
        marginal_cost=35,
        no_load_cost=300,
        startup_cost=1500,
        min_up=3,
        min_down=2,
    ),
    GeneratorSchema(
        name="Peaker",
        min_output=20,
        max_output=100,
        marginal_cost=80,
        no_load_cost=100,
        startup_cost=200,
        min_up=1,
        min_down=1,
    ),
]
ALL_ON = outputs(300, 200, 100)
# From the baseload bus to the mid-merit bus, and from there to the peaker bus.
LINES = [LineSchema(sender=0, receiver=1, capacity=150), LineSchema(sender=1, receiver=2, capacity=50)]
CONFIG = UnitCommitmentEnvSchema(
    id=GymId.UNIT_COMMITMENT,
    n_buses=3,
    generators=GENERATORS,
    lines=LINES,
    scenarios="scenarios.parquet",
)
# Two days, each with the same demand in every hour: (scenarios, hours, buses) in MW.
SCENARIOS = np.array([[150.0, 100.0, 50.0], [200.0, 150.0, 75.0]])[:, np.newaxis, :].repeat(HORIZON + 1, axis=1)


@pytest.fixture()
def env() -> UnitCommitment:
    env = UnitCommitment(CONFIG, SCENARIOS)
    env.reset(seed=123)
    return env


def test_reset_plays_one_of_the_scenarios() -> None:
    env = UnitCommitment(CONFIG, SCENARIOS)
    played = set()
    for seed in range(10):
        env.reset(seed=seed)
        assert (env.demand == SCENARIOS[0]).all() or (env.demand == SCENARIOS[1]).all()
        played.add(env.demand[0, 0])
    assert played == {150.0, 200.0}


def test_reward_is_minus_the_cost_of_the_hour(env: UnitCommitment) -> None:
    env.demand[0] = [300, 0, 50]
    _, reward, _, _, info = env.step(outputs(300, 0, 50))
    fuel = (500 + 20 * 300) + (100 + 80 * 50)
    assert info["cost"] == fuel + 5000 + 200  # the baseload generator and the peaker start
    assert reward == -info["cost"] / REWARD_SCALE


def test_demand_that_is_not_served_is_charged_as_imbalance(env: UnitCommitment) -> None:
    env.demand[0] = [350, 0, 0]
    _, _, _, _, info = env.step(outputs(300, 0, 0))
    assert info["cost"] == 500 + 20 * 300 + 5000 + 1000 * 50
    assert env.costs[0].tolist() == [500 + 20 * 300, 5000, 1000 * 50]  # fuel, start-up, imbalance


def test_output_above_the_demand_is_charged_as_imbalance(env: UnitCommitment) -> None:
    env.demand[0] = [250, 0, 0]
    env.step(outputs(300, 0, 0))
    assert env.costs[0].tolist() == [500 + 20 * 300, 5000, 1000 * 50]


def test_lines_carry_what_a_bus_produces_beyond_its_demand(env: UnitCommitment) -> None:
    env.demand[0] = [150, 100, 50]
    _, _, _, _, info = env.step(outputs(300, 0, 0, to_mid_merit=150, to_peaker=50))
    assert info["cost"] == 500 + 20 * 300 + 5000  # every bus has what it demands


def test_imbalance_is_counted_at_each_bus(env: UnitCommitment) -> None:
    env.demand[0] = [150, 100, 50]
    env.step(outputs(300, 0, 0, to_mid_merit=100))
    # The baseload bus keeps 50 MW too many and the peaker bus receives none of its 50 MW.
    assert env.costs[0].tolist() == [500 + 20 * 300, 5000, 1000 * (50 + 50)]


def test_flow_stays_within_the_capacity_of_its_line(env: UnitCommitment) -> None:
    with pytest.raises(ValueError, match="capacity of a line"):
        env.step(outputs(300, 0, 0, to_mid_merit=151))
    with pytest.raises(ValueError, match="capacity of a line"):
        env.step(outputs(0, 200, 0, to_mid_merit=-151))  # towards the baseload bus


def test_bus_sends_no_more_than_it_produces_and_receives(env: UnitCommitment) -> None:
    with pytest.raises(ValueError, match="more from a bus"):
        env.step(outputs(300, 0, 0, to_mid_merit=20, to_peaker=30))  # the mid-merit bus receives 20 MW


def test_running_generator_stays_within_its_output_range(env: UnitCommitment) -> None:
    with pytest.raises(ValueError, match="output range"):
        env.step(outputs(100, 0, 0))  # the baseload generator produces at least 150 MW


def test_minimum_up_and_down_times_are_enforced(env: UnitCommitment) -> None:
    env.step(outputs(0, 100, 0))
    with pytest.raises(ValueError, match="minimum up or down time"):
        env.step(outputs(0, 0, 0))  # started an hour ago, the mid-merit generator stays on
    for _ in range(2):
        env.step(outputs(0, 100, 0))

    env.step(outputs(0, 0, 0))
    with pytest.raises(ValueError, match="minimum up or down time"):
        env.step(outputs(0, 100, 0))  # stopped an hour ago, the mid-merit generator stays off
    _, _, _, _, info = env.step(outputs(0, 0, 50))  # the peaker may start again
    # The other two buses receive nothing, and the peaker produces more than its own bus demands.
    imbalance = env.demand[4, :2].sum() + (50 - env.demand[4, 2])
    assert info["cost"] == pytest.approx(100 + 80 * 50 + 200 + 1000 * imbalance)


def test_episode_lasts_a_day_and_is_reproducible() -> None:
    episodes = []
    for _ in range(2):
        env = make(GymId.UNIT_COMMITMENT, val=False)
        obs, _ = env.reset(seed=7)
        generators = get_unit_commitment_config().generators
        all_on_without_flows = np.zeros_like(env.action_space.sample())
        all_on_without_flows[: len(generators)] = [generator.max_output for generator in generators]
        observations, rewards, terminated = [obs], [], False
        while not terminated:
            obs, reward, terminated, _, _ = env.step(all_on_without_flows)
            assert env.observation_space.contains(obs)
            observations.append(obs)
            rewards.append(reward)
        assert len(rewards) == HORIZON
        episodes.append((np.array(observations), rewards))
    assert np.array_equal(episodes[0][0], episodes[1][0])
    assert episodes[0][1] == episodes[1][1]


def test_render_draws_the_played_hours(env: UnitCommitment) -> None:
    blank = env.render()
    env.step(ALL_ON)
    frame = env.render()
    assert frame.shape == blank.shape == (600, 800, 3)
    assert frame.dtype == np.uint8
    assert not np.array_equal(frame, blank)


def test_close_stops_the_browser_that_render_started(env: UnitCommitment) -> None:
    env.render()
    env.close()
    with pytest.warns(RuntimeWarning, match="Server already closed"):
        kaleido.stop_sync_server()
    assert env.render().shape == (600, 800, 3)  # a closed env starts a browser again when it renders
    env.close()


def test_close_without_a_render_does_not_import_kaleido() -> None:
    """Importing kaleido reads the command line of the running program."""
    code = (
        "import sys; from litrl.env.unit_commitment import UnitCommitment; "
        "env = UnitCommitment.from_config(); env.reset(seed=0); env.close(); print('kaleido' in sys.modules)"
    )
    result = subprocess.run(  # nosec B603  # fixed command, no outside input
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


def test_figure_plots_the_played_hours(env: UnitCommitment) -> None:
    env.demand[0] = [400, 200, 100]
    env.step(ALL_ON)
    traces = {trace.name: list(trace.y) for trace in env.figure().data}
    assert [traces[generator] for generator in ("Baseload", "Mid-merit", "Peaker")] == [[300], [200], [100]]
    assert traces["Fuel"] == [(500 + 20 * 300) + (300 + 35 * 200) + (100 + 80 * 100)]
    assert traces["Start-up"] == [5000 + 1500 + 200]
    assert traces["Imbalance"] == [1000 * 100]
    assert len(traces["Demand"]) == HORIZON

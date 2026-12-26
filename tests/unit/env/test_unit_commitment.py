import numpy as np
import pytest

from litrl.env.make import make
from litrl.env.unit_commitment import HORIZON, REWARD_SCALE, UnitCommitment, dispatch

BASELOAD, ALL_OFF, BASELOAD_AND_MID, BASELOAD_AND_PEAKER, ALL_ON = 0b001, 0b000, 0b011, 0b101, 0b111


@pytest.fixture()
def env() -> UnitCommitment:
    env = UnitCommitment()
    env.reset(seed=123)
    return env


def test_dispatch_fills_the_cheapest_generators_first() -> None:
    # Every generator runs at its minimum, then the baseload fills up before the mid-merit one.
    assert dispatch(np.array([True, True, True]), demand=450).tolist() == [300, 130, 20]


def test_dispatch_keeps_the_minimum_output_above_the_demand() -> None:
    assert dispatch(np.array([True, True, False]), demand=100).tolist() == [150, 80, 0]


def test_reward_is_minus_the_cost_of_the_hour(env: UnitCommitment) -> None:
    env.demand[0] = 350
    _, reward, _, _, info = env.step(np.int64(BASELOAD_AND_PEAKER))
    fuel = (500 + 20 * 300) + (100 + 80 * 50)
    assert info["cost"] == fuel + 200  # the peaker starts
    assert reward == -info["cost"] / REWARD_SCALE


def test_lost_load_is_charged(env: UnitCommitment) -> None:
    env.demand[0] = 350
    _, _, _, _, info = env.step(np.int64(BASELOAD))
    assert info["cost"] == 500 + 20 * 300 + 1000 * 50


def test_mask_enforces_minimum_up_and_down_times(env: UnitCommitment) -> None:
    _, info = env.reset(seed=123)
    assert info["action_mask"].tolist() == [1] * 8  # every generator may switch at the start of the day

    _, _, _, _, info = env.step(np.int64(BASELOAD_AND_MID))
    mid_runs = [action >> 1 & 1 for action in range(8)]
    assert info["action_mask"].tolist() == mid_runs  # started an hour ago, the mid-merit generator stays on

    with pytest.raises(ValueError, match="minimum up or down time"):
        env.step(np.int64(BASELOAD))
    for _ in range(2):
        _, _, _, _, info = env.step(np.int64(BASELOAD_AND_MID))
    assert info["action_mask"].tolist() == [1] * 8

    _, _, _, _, info = env.step(np.int64(ALL_OFF))
    assert info["action_mask"].tolist() == [1, 0, 0, 0, 1, 0, 0, 0]  # only the peaker may start again


def test_episode_lasts_a_day_and_is_reproducible() -> None:
    episodes = []
    for _ in range(2):
        env = make("UnitCommitment-v0", val=False)
        obs, _ = env.reset(seed=7)
        observations, rewards, terminated = [obs], [], False
        while not terminated:
            obs, reward, terminated, _, _ = env.step(ALL_ON)
            assert env.observation_space.contains(obs)
            observations.append(obs)
            rewards.append(reward)
        assert len(rewards) == HORIZON
        episodes.append((np.array(observations), rewards))
    assert np.array_equal(episodes[0][0], episodes[1][0])
    assert episodes[0][1] == episodes[1][1]


def test_render_draws_the_dispatched_hours(env: UnitCommitment) -> None:
    blank = env.render()
    env.step(np.int64(ALL_ON))
    frame = env.render()
    assert frame.shape == blank.shape
    first_hour = slice(0, frame.shape[1] // HORIZON)
    assert not np.array_equal(frame[:, first_hour], blank[:, first_hour])
    assert np.array_equal(frame[:, first_hour.stop :], blank[:, first_hour.stop :])

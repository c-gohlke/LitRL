import numpy as np
import pytest
from gymnasium.spaces import Box, Discrete

from litrl import make
from litrl.common.agent import RandomMultiAgent
from litrl.env.typing import PettingZooId

N_COLUMNS = 7
BOARD_SHAPE = (6, 7, 2)


def test_spaces_are_available_before_reset() -> None:
    """Models read the spaces to build their networks before they ever reset the env."""
    env = make(PettingZooId.CONNECT_FOUR)
    assert isinstance(env.action_space, Discrete)
    assert env.action_space.n == N_COLUMNS
    assert isinstance(env.observation_space, Box)
    assert env.observation_space.shape == BOARD_SHAPE


def test_spaces_are_the_same_after_reset() -> None:
    env = make(PettingZooId.CONNECT_FOUR, opponent=RandomMultiAgent(np.random.default_rng(0)))
    action_space, observation_space = env.action_space, env.observation_space
    for seed in range(4):  # the agent's seat is drawn at reset
        obs, _ = env.reset(seed=seed)
        assert env.action_space == action_space
        assert env.observation_space == observation_space
        assert obs.shape == BOARD_SHAPE


def test_playing_without_an_opponent_is_refused() -> None:
    env = make(PettingZooId.CONNECT_FOUR)
    with pytest.raises(ValueError, match="no opponent"):
        env.reset(seed=0)


def test_an_opponent_set_after_construction_plays() -> None:
    env = make(PettingZooId.CONNECT_FOUR)
    env.opponent = RandomMultiAgent(np.random.default_rng(0))  # type: ignore[attr-defined]  # `make` returns the base env type
    obs, _ = env.reset(seed=0)
    next_obs, *_ = env.step(0)
    assert next_obs.sum() == obs.sum() + 2  # the agent's piece and the opponent's

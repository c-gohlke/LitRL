import numpy as np
import pytest

from litrl.algo.mcts.rollout import VanillaRollout
from litrl.common.agent import RandomMultiAgent
from litrl.env.connect_four import ConnectFour

SEED = 123
MOVES = 20


def moves(seed: int) -> list[int]:
    env = ConnectFour()
    env.reset(seed=0)
    agent = RandomMultiAgent[int, tuple[int, ...], tuple[int, ...], str](np.random.default_rng(seed))
    return [int(agent.get_action(env)) for _ in range(MOVES)]


def test_random_agents_with_the_same_seed_act_the_same() -> None:
    assert moves(SEED) == moves(SEED)
    assert moves(SEED) != moves(SEED + 1)


def test_random_agent_needs_a_generator() -> None:
    with pytest.raises(TypeError, match="np_random"):
        RandomMultiAgent()  # type: ignore[call-arg]


def test_rollout_needs_an_agent() -> None:
    with pytest.raises(TypeError, match="rollout_agent"):
        VanillaRollout()  # type: ignore[call-arg]

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from litrl import make
from litrl.algo.mcts import agent as mcts_agent_module
from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.common.agent import RandomMultiAgent
from litrl.env.typing import PettingZooId

N_GAMES = 4
SIMULATIONS = 20
SEED = 123


@pytest.fixture()
def trees_built(monkeypatch: pytest.MonkeyPatch) -> list[MCTS]:
    """Collect every search tree the MCTS agent builds from scratch."""
    built: list[MCTS] = []

    class CountedMCTS(MCTS):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(mcts_agent_module, "MCTS", CountedMCTS)
    return built


def play_game(env: Any, rng: np.random.Generator) -> int:
    """Play random legal moves against the env's opponent and return the number of moves the learner made."""
    _, info = env.reset()
    terminated = truncated = False
    moves = 0
    while not (terminated or truncated):
        action = rng.choice(np.flatnonzero(info["action_mask"]))
        _, _, terminated, truncated, info = env.step(action)
        moves += 1
    return moves


def test_mcts_opponent_builds_one_tree_per_game(trees_built: list[MCTS]) -> None:
    opponent = MCTSAgent(
        MCTSConfig(
            simulations=SIMULATIONS, evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED)))
        )
    )
    env = make(id=PettingZooId.CONNECT_FOUR, opponent=opponent)
    env.reset(seed=123)
    trees_built.clear()
    rng = np.random.default_rng(123)

    for game in range(1, N_GAMES + 1):
        assert play_game(env, rng) > 1  # long enough for the opponent to move more than once
        assert len(trees_built) == game


def test_followed_tree_keeps_the_search_below_the_played_moves() -> None:
    opponent = MCTSAgent(
        MCTSConfig(
            simulations=SIMULATIONS, evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED)))
        )
    )
    env = make(id=PettingZooId.CONNECT_FOUR, opponent=opponent)
    board: Any = env.unwrapped
    _, info = env.reset(seed=123)
    if opponent.mcts is None:  # the learner moves first: let the opponent answer once so that it has a tree
        _, _, _, _, info = env.step(np.flatnonzero(info["action_mask"])[0])
    assert opponent.mcts is not None
    tree = opponent.mcts
    assert tree.root.depth == board.episode_steps
    assert 0 < tree.root.visits < SIMULATIONS  # only the share of the search that went through the played move

    env.step(np.flatnonzero(info["action_mask"])[0])
    assert opponent.mcts is tree
    assert tree.root.depth == board.episode_steps
    assert tree.root.visits > 0

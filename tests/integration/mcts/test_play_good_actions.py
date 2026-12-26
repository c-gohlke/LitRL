import numpy as np
import pytest

from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.common.agent import RandomMultiAgent
from litrl.env.connect_four import ConnectFour

SEED = 123


class TestPlayGoodActions:
    @pytest.mark.parametrize(
        ("connect_four", "simulations", "expected_action"),
        [("board34_p0", 50, 3), ("board34_p1", 50, 4)],
        indirect=["connect_four"],
    )
    def test_find_winning_play(
        self,
        connect_four: ConnectFour,
        simulations: int,
        expected_action: int,
    ) -> None:
        mcts_config = MCTSConfig(
            simulations=simulations, evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED)))
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        action = mcts.get_action()
        assert mcts.root.edges[action].reward_sum == mcts.root.edges[action].visits
        assert action == expected_action

    @pytest.mark.parametrize(
        ("connect_four", "simulations", "expected_action"),
        [("board_fork_23_p0", 250, 4), ("board_block_fork_23_p0", 500, 4), ("board_block_fork_23_p1", 500, 4)],
        indirect=["connect_four"],
    )
    def test_find_fork(
        self,
        connect_four: ConnectFour,
        simulations: int,
        expected_action: int,
    ) -> None:
        mcts_config = MCTSConfig(
            simulations=simulations, evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED)))
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        action = mcts.get_action()
        assert action == expected_action

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from litrl.algo.mcts.edge import Edge
from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.node import ChildNode, Node, Root
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.algo.mcts.typing import MctsActionType
from litrl.algo.mcts.value import Winrate
from litrl.common.agent import RandomMultiAgent

if TYPE_CHECKING:
    from litrl.env.connect_four import ConnectFour

SEED = 123


def assert_equals(a: dict[str, Any], b: dict[str, Any]) -> None:
    """Test recursively that all of the root node's values are equal."""
    assert len(a) == len(b)
    for (new_key, new_val), (key, val) in zip(a.items(), b.items()):
        assert new_key == key
        assert type(new_key) == type(key)
        if key in ["parent_edge", "parent"]:  # prevent infinite recursion
            continue
        if type(new_val) in [dict]:
            assert_equals(new_val, val)
        elif type(new_val) in [Edge, Root, Node, ChildNode, Winrate]:
            # new_val == val may return False even if all vals are equal
            assert_equals(new_val.__dict__, val.__dict__)
        else:
            assert new_val == val


class TestReproducibility:
    def test_env_reproducibility(self, connect_four: ConnectFour) -> None:
        for _ in range(50):
            connect_four.reset(seed=123)
            action = connect_four.action_space(agent="player_0").sample()
            assert action == 0

        for _ in range(50):
            connect_four.reset(seed=124)
            action = connect_four.action_space(agent="player_0").sample()
            assert action == 6

    def test_mcts_reproducibility(
        self,
        connect_four: ConnectFour,
        simulations: int = 1,
    ) -> None:
        mcts_config = MCTSConfig(
            simulations=simulations, evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED)))
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.get_action()
        assert mcts.root.visits == simulations
        new_mcts_config = MCTSConfig(
            simulations=simulations, evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED)))
        )
        new_mcts = MCTS(env=connect_four, cfg=new_mcts_config)
        new_mcts.get_action()

        assert_equals(new_mcts.root.__dict__, mcts.root.__dict__)

    def test_node_selection(
        self,
        connect_four: ConnectFour,
        simulations: int = 1,
        n_runs: int = 10,
    ) -> None:
        expected_selection = None
        for _ in range(n_runs):
            mcts_config = MCTSConfig(
                simulations=simulations,
                evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED))),
            )
            mcts = MCTS(env=connect_four, cfg=mcts_config)
            mcts.get_action()

            # check consistent selection
            selection = None
            for key, val in mcts.root.edges.items():
                if val.visits != 0:
                    assert selection is None
                    selection = key
            assert selection is not None
            if expected_selection is None:
                expected_selection = selection
            else:
                assert selection == expected_selection

    def test_rollout(
        self,
        connect_four: ConnectFour,
        n_runs: int = 10,
    ) -> None:
        expected_board = None
        for _ in range(n_runs):
            rollout = VanillaRollout(
                rollout_agent=RandomMultiAgent[Any, Any, MctsActionType, Any](
                    np_random=np.random.default_rng(seed=123),
                ),
            )
            new_env = connect_four.copy()
            rollout.evaluate(
                new_env,
                "player_0",
            )
            board = new_env.board
            if expected_board is None:
                expected_board = board
            else:
                assert board == expected_board

    def test_agent(
        self,
        connect_four: ConnectFour,
        n_runs: int = 10,
    ) -> None:
        expected_action = None
        for _ in range(n_runs):
            agent = RandomMultiAgent[Any, Any, MctsActionType, Any]()
            agent.seed(seed=123)
            action = agent.get_action(connect_four)
            if expected_action is None:
                expected_action = action
            else:
                assert action == expected_action

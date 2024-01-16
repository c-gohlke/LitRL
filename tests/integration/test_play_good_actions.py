import pytest
from conftest import NodeFixtures

from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.mcts_config import MCTSConfigBuilder
from litrl.env.connect_four import ConnectFour


class TestPlayGoodActions(NodeFixtures):
    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_find_winning_play(
        self,
        connect_four: ConnectFour,
        simulations: int = 50,
    ) -> None:
        mcts_config = MCTSConfigBuilder().set_simulations(simulations).build()
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        action = mcts.get_action()
        assert mcts._root.edges[action].reward_sum == mcts._root.edges[action].visits
        assert action == 3

    @pytest.mark.parametrize("connect_four", ["board34_p1"], indirect=True)
    def test_block_winning_play2(  # TODO parametrize
        self,
        connect_four: ConnectFour,
        simulations: int = 50,
    ) -> None:
        mcts_config = MCTSConfigBuilder().set_simulations(simulations).build()
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        action = mcts.get_action()
        assert mcts._root.edges[action].reward_sum == mcts._root.edges[action].visits
        assert action == 4

    @pytest.mark.parametrize("connect_four", ["board_fork_23_p0"], indirect=True)
    def test_find_winning_fork(
        self,
        connect_four: ConnectFour,
        simulations: int = 250,
    ) -> None:
        """Playing action 4 allows for a fork, where the opponent can't block column 1 and 5 in 1 turn."""
        mcts_config = MCTSConfigBuilder().set_simulations(simulations).build()
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        action = mcts.get_action()
        assert action == 4

    @pytest.mark.parametrize("connect_four", ["board_block_fork_23_p0"], indirect=True)
    def test_block_losing_fork_p0(
        self,
        connect_four: ConnectFour,
        simulations: int = 500,
    ) -> None:
        mcts_config = MCTSConfigBuilder().set_simulations(simulations).build()
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        action = mcts.get_action()
        assert action == 4

    @pytest.mark.parametrize("connect_four", ["board_block_fork_23_p1"], indirect=True)
    def test_block_losing_fork_p1(
        self,
        connect_four: ConnectFour,
        simulations: int = 500,
    ) -> None:
        mcts_config = MCTSConfigBuilder().set_simulations(simulations).build()
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        action = mcts.get_action()
        assert action == 4

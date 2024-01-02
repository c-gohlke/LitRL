import pytest
from conftest import NodeFixtures

from litrl.algo.mcts.mcts import MCTS, MCTSConfig
from litrl.algo.mcts.rollout import HardcodedRolloutAgent, VanillaRollout
from litrl.algo.mcts.select import HardcodedSelectionStrategy
from litrl.env.connect_four import ConnectFour


class TestMCTS(NodeFixtures):
    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_mcts_winning_select(self, connect_four: ConnectFour) -> None:
        mcts_config = MCTSConfig(
            selection_strategy=HardcodedSelectionStrategy(actions=iter([3])),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.simulate()
        assert mcts._root.visits == 1
        assert mcts._root.reward_sum == 1
        assert mcts._root._edges[3].visits == 1
        assert mcts._root._edges[3].reward_sum == 1

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_mcts_losing_select(self, connect_four: ConnectFour) -> None:
        mcts_config = MCTSConfig(
            selection_strategy=HardcodedSelectionStrategy(actions=iter([2, 4])),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.simulate()
        assert mcts._root.visits == 1
        assert mcts._root.reward_sum == 0

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_mcts_winning_rollout(self, connect_four: ConnectFour) -> None:
        mcts_config = MCTSConfig(
            selection_strategy=HardcodedSelectionStrategy(actions=iter([2, 2])),
            rollout_strategy=VanillaRollout(
                rollout_agent=HardcodedRolloutAgent(actions=iter([3])),
            ),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.simulate()
        assert mcts._root.visits == 1
        assert mcts._root.reward_sum == 1

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_mcts_losing_rollout(self, connect_four: ConnectFour) -> None:
        mcts_config = MCTSConfig(
            selection_strategy=HardcodedSelectionStrategy(actions=iter([2, 2])),
            rollout_strategy=VanillaRollout(
                rollout_agent=HardcodedRolloutAgent(actions=iter([2, 4])),
            ),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.simulate()
        assert mcts._root.visits == 1
        assert mcts._root.reward_sum == 0

    def test_run_n_simulations(
        self,
        connect_four: ConnectFour,
        simulations: int = 3,
    ) -> None:
        mcts_config = MCTSConfig(
            simulations=simulations,
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.get_action()
        assert mcts._root.visits == simulations

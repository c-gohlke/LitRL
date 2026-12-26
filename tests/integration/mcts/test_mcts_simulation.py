import numpy as np
import pytest

from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import HardcodedRolloutAgent, VanillaRollout
from litrl.algo.mcts.select import HardcodedSelectionStrategy
from litrl.common.agent import RandomMultiAgent
from litrl.env.connect_four import ConnectFour

SEED = 123


class TestMCTS:
    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_mcts_winning_select(self, connect_four: ConnectFour) -> None:
        mcts_config = MCTSConfig(
            simulations=1,
            evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED))),
            selection_strategy=HardcodedSelectionStrategy(actions=iter([3])),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.simulate()
        assert mcts.root.visits == 1
        assert mcts.root.reward_sum == 1
        assert mcts.root.edges[3].visits == 1
        assert mcts.root.edges[3].reward_sum == 1

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_mcts_losing_select(self, connect_four: ConnectFour) -> None:
        mcts_config = MCTSConfig(
            simulations=1,
            evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED))),
            selection_strategy=HardcodedSelectionStrategy(actions=iter([2, 4])),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.simulate()
        assert mcts.root.visits == 1
        assert mcts.root.reward_sum == -1

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_mcts_winning_rollout(self, connect_four: ConnectFour) -> None:
        mcts_config = MCTSConfig(
            simulations=1,
            evaluation_strategy=VanillaRollout(rollout_agent=HardcodedRolloutAgent(actions=iter([3]))),
            selection_strategy=HardcodedSelectionStrategy(actions=iter([2, 2])),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.simulate()
        assert mcts.root.visits == 1
        assert mcts.root.reward_sum == 1

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_mcts_losing_rollout(self, connect_four: ConnectFour) -> None:
        mcts_config = MCTSConfig(
            simulations=1,
            evaluation_strategy=VanillaRollout(rollout_agent=HardcodedRolloutAgent(actions=iter([2, 4]))),
            selection_strategy=HardcodedSelectionStrategy(actions=iter([2, 2])),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.simulate()
        assert mcts.root.visits == 1
        assert mcts.root.reward_sum == -1

    def test_run_n_simulations(
        self,
        connect_four: ConnectFour,
        simulations: int = 3,
    ) -> None:
        mcts_config = MCTSConfig(
            simulations=simulations, evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED)))
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.get_action()
        assert mcts.root.visits == simulations

    @pytest.mark.parametrize("connect_four", ["full_board2_p1"], indirect=True)
    def test_illegal_actions(
        self,
        connect_four: ConnectFour,
        simulations: int = 50,
    ) -> None:
        mcts_config = MCTSConfig(
            simulations=simulations, evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED)))
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.get_action()
        assert mcts.root.visits == simulations

    def test_agent_step(
        self,
        connect_four: ConnectFour,
        simulations: int = 50,
    ) -> None:
        mcts_config = MCTSConfig(
            simulations=simulations, evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED)))
        )
        agent = MCTSAgent(mcts_config)
        action = agent.get_action(connect_four)
        agent.step(connect_four, action)
        assert agent.mcts is not None
        assert agent.mcts.root.depth == 1
        assert agent.mcts.root.visits > 0
        assert agent.mcts.root.visits < simulations

    @pytest.mark.parametrize("n_steps", [1, 2])
    def test_agent_reset_restores_root_perspective(
        self,
        connect_four: ConnectFour,
        n_steps: int,
        simulations: int = 20,
    ) -> None:
        """After a reset the rewards must be scored for the player to move at the game root again."""
        mcts_config = MCTSConfig(
            simulations=simulations, evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED)))
        )
        agent = MCTSAgent(mcts_config)
        for _ in range(n_steps):
            agent.step(connect_four, agent.get_action(connect_four))
        assert agent.mcts is not None
        assert agent.mcts.root.depth == n_steps

        agent.reset(connect_four)
        assert agent.mcts.root is agent.game_root
        assert agent.mcts.root.depth == 0

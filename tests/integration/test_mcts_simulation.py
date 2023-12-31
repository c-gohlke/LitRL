# from conftest import MCTSFixtures

# from litrl.algo.mcts.mcts import MCTS, MCTSConfig
# from litrl.algo.mcts.rollout import VanillaRollout
# from litrl.env.set_state import set_state
# from litrl.env.typing import MultiAgentEnv
# from litrl.env.connect_four import Board


# class TestMCTS(MCTSFixtures):
#     def test_mcts_winning_select(self, env: MultiAgentEnv, board34: Board) -> None:
#         set_state(env=env, board=board34)
#         mcts_config = MCTSConfig(
#             selection_strategy=HardcodedSelectionStrategy(iter([3])),
#         )
#         mcts = MCTS(env, cfg=mcts_config)
#         mcts.simulate()
#         assert mcts._root.visits == 1
#         assert mcts._root.reward_sum == 1
#         assert mcts._root._edges[3]._visits == 1
#         assert mcts._root._edges[3]._reward_sum == 1

#     def test_reproducibility(self, env: MultiAgentEnv, board34: Board) -> None:
#         set_state(env=env, board=board34)
#         action = env.action_space(agent="player_0").sample()
#         assert action == 3

#     def test_mcts_losing_select(self, env: MultiAgentEnv, board34: Board) -> None:
#         set_state(env, board=board34)
#         mcts_config = MCTSConfig(
#             selection_strategy=HardcodedSelectionStrategy(iter([2, 4])),
#         )
#         mcts = MCTS(env, cfg=mcts_config)
#         mcts.simulate()
#         assert mcts._root.visits == 1
#         assert mcts._root.reward_sum == 0

#     def test_mcts_winning_rollout(self, env: MultiAgentEnv, board34: Board) -> None:
#         set_state(env=env, board=board34)
#         mcts_config = MCTSConfig(
#             selection_strategy=HardcodedSelectionStrategy(iter([2, 2])),
#             rollout_strategy=VanillaRollout(rollout_agent=HardcodedRolloutAgent(iter([3]))),
#         )
#         mcts = MCTS(env=env, cfg=mcts_config)
#         mcts.simulate()
#         assert mcts._root.visits == 1
#         assert mcts._root.reward_sum == 1

#     def test_mcts_losing_rollout(self, env: MultiAgentEnv, board34: Board) -> None:
#         set_state(env, board34)
#         mcts_config = MCTSConfig(
#             selection_strategy=HardcodedSelectionStrategy(iter([2, 2])),
#             rollout_strategy=VanillaRollout(HardcodedRolloutAgent(iter([2, 4]))),
#         )
#         mcts = MCTS(env, mcts_config)
#         mcts.simulate()
#         assert mcts._root.visits == 1
#         assert mcts._root.reward_sum == 0

#     def test_run_n_simulations(self, env: MultiAgentEnv, simulations: int = 3):
#         mcts_config = MCTSConfig(
#             simulations=simulations,
#         )
#         mcts = MCTS(env, mcts_config)
#         mcts.get_action()
#         assert mcts._root.visits == simulations

#     def test_find_winning_play(
#         self,
#         env: MultiAgentEnv,
#         board34: Board,
#         simulations: int = 50,
#     ):
#         set_state(env, board34)
#         mcts_config = MCTSConfig(
#             simulations=simulations,
#         )
#         mcts = MCTS(env, mcts_config)
#         action = mcts.get_action()
#         assert (
#             mcts._root._edges[action]._reward_sum == mcts._root._edges[action]._visits
#         )
#         assert action == 3

#     def test_find_opponent_winning_play(
#         self,
#         env: MultiAgentEnv,
#         board34_opponent: Board,
#         config50: MCTSConfig,
#     ):
#         set_state(env, board34_opponent)
#         mcts = MCTS(env, config50)
#         action = mcts.get_action()
#         assert (
#             mcts._root._edges[action]._reward_sum == mcts._root._edges[action]._visits
#         )
#         assert action == 4

#     def test_find_winning_fork(
#         self,
#         env: MultiAgentEnv,
#         board_fork_23: Board,
#         simulations: int = 90,
#     ):
#         """Playing action 4 allows for a fork, where the opponent can't block column 1 and 5 in 1 turn"""
#         set_state(env, board_fork_23)
#         mcts_config = MCTSConfig(
#             simulations=simulations,
#         )
#         mcts = MCTS(env, mcts_config)
#         action = mcts.get_action()
#         assert action == 4

#     def test_block_losing_fork(
#         self,
#         env: MultiAgentEnv,
#         board_fork_23_opponent: Board,
#         simulations: int = 90,
#     ):
#         set_state(env, board_fork_23_opponent)
#         mcts_config = MCTSConfig(
#             simulations=simulations,
#         )
#         mcts = MCTS(env, mcts_config)
#         action = mcts.get_action()
#         assert action == 4

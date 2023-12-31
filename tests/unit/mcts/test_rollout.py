# from conftest import ConnectFourFixtures, MCTSFixtures

# from litrl.algo.mcts.rollout import HardcodedRolloutAgent, VanillaRollout
# from litrl.env.connect_four import ConnectFour


# class TestRollout(MCTSFixtures, ConnectFourFixtures):
#     def test_rollout_win(self, connect4_34_p0: ConnectFour) -> None:
#         rollout = VanillaRollout(rollout_agent=HardcodedRolloutAgent(iter([3])))
#         reward = rollout.rollout(connect4_34_p0, as_player="player_0")
#         assert reward == 1
#         reward = rollout.rollout(connect4_34_p0, as_player="player_1")
#         assert reward == 0

#     def test_rollout_lose(self, connect4_34_p0: ConnectFour) -> None:
#         rollout = VanillaRollout(rollout_agent=HardcodedRolloutAgent(iter([2, 4])))
#         reward = rollout.rollout(connect4_34_p0, as_player="player_0")
#         assert reward == 0
#         reward = rollout.rollout(connect4_34_p0, as_player="player_1")
#         assert reward == 1

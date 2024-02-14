import pytest

from litrl.algo.mcts.rollout import HardcodedRolloutAgent, VanillaRollout
from litrl.env.connect_four import ConnectFour
from tests.fixtures.algo.mcts import MCTSFixtures
from tests.fixtures.env.connect_four import ConnectFourFixtures


class TestRollout(MCTSFixtures, ConnectFourFixtures):
    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_rollout_win(self, connect_four: ConnectFour) -> None:
        rollout = VanillaRollout(rollout_agent=HardcodedRolloutAgent(iter([3])))
        reward = rollout.evaluate(connect_four, as_player="player_0")
        assert reward == 1
        reward = rollout.evaluate(connect_four, as_player="player_1")
        assert reward == 0

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_rollout_lose(self, connect_four: ConnectFour) -> None:
        rollout = VanillaRollout(rollout_agent=HardcodedRolloutAgent(iter([2, 4])))
        reward = rollout.evaluate(connect_four, as_player="player_0")
        assert reward == 0
        reward = rollout.evaluate(connect_four, as_player="player_1")
        assert reward == 1

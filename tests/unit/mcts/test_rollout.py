from types import SimpleNamespace
from typing import Any

import pytest

from litrl.algo.mcts.rollout import HardcodedRolloutAgent, VanillaRollout
from litrl.env.connect_four import ConnectFour
from tests.fixtures.algo.mcts import MCTSFixtures
from tests.fixtures.env.connect_four import ConnectFourFixtures


class FinishedGame:
    """A finished game, seen by the player whose turn it would be."""

    def __init__(self, reward: float) -> None:
        self.reward = reward
        self.unwrapped = SimpleNamespace(agent_selection="player_0")

    def last(self) -> tuple[None, float, bool, bool, dict[str, Any]]:
        return None, self.reward, True, False, {}


class TestRollout(MCTSFixtures, ConnectFourFixtures):
    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_rollout_win(self, connect_four: ConnectFour) -> None:
        rollout = VanillaRollout(rollout_agent=HardcodedRolloutAgent(iter([3])))
        reward = rollout.evaluate(connect_four, as_player="player_0")
        assert reward == 1
        reward = rollout.evaluate(connect_four, as_player="player_1")
        assert reward == -1

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_rollout_lose(self, connect_four: ConnectFour) -> None:
        rollout = VanillaRollout(rollout_agent=HardcodedRolloutAgent(iter([2, 4])))
        reward = rollout.evaluate(connect_four, as_player="player_0")
        assert reward == -1
        reward = rollout.evaluate(connect_four, as_player="player_1")
        assert reward == 1

    @pytest.mark.parametrize("as_player", ["player_0", "player_1"])
    def test_rollout_draw(self, as_player: str) -> None:
        reward = VanillaRollout().evaluate(FinishedGame(reward=0), as_player=as_player)  # type: ignore[arg-type]
        assert reward == 0

    @pytest.mark.parametrize(("as_player", "expected"), [("player_0", -1), ("player_1", 1)])
    def test_rollout_finished_game(self, as_player: str, expected: float) -> None:
        reward = VanillaRollout().evaluate(FinishedGame(reward=-1), as_player=as_player)  # type: ignore[arg-type]
        assert reward == expected

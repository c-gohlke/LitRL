import pytest

from litrl.algo.mcts.node import Root
from litrl.algo.mcts.value import Winrate, outcome_to_value
from tests.fixtures.algo.node import NodeFixtures


@pytest.mark.parametrize(("outcome", "value"), [(-1, 0), (0, 0.5), (1, 1)])
def test_outcome_to_value(outcome: float, value: float) -> None:
    assert outcome_to_value(outcome) == value


class TestWinrate(NodeFixtures):
    def test_winrate_converts_stored_outcomes(self, expanded_root: Root) -> None:
        edge = expanded_root.edges[0]
        assert Winrate().value(edge) is None
        for outcome in (1, 1, -1, 0):
            edge.update(outcome)
        assert edge.reward_sum == 1
        assert Winrate().value(edge) == pytest.approx(0.625)

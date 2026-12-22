import pytest

from litrl.algo.mcts.expansion import VanillaExpansion
from litrl.algo.mcts.node import Root
from litrl.algo.mcts.typing import MultiAgentMctsEnv
from tests.fixtures.algo.node import NodeFixtures


class TestMCTS(NodeFixtures):
    def test_expand(
        self,
        connect_four: MultiAgentMctsEnv,
        vanilla_expansion: VanillaExpansion,
    ) -> None:
        root = Root(connect_four)
        assert root.n_children == 0
        assert root.depth == 0
        vanilla_expansion.expand(env=connect_four, node=root)
        assert root.n_children == 7
        for child in root.children.values():
            assert child.visits == 0
            assert child.reward_sum == 0
            assert child.depth == 1

    @pytest.mark.parametrize("connect_four", ["full_board0_p0", "full_board0_p1"], indirect=["connect_four"])
    def test_expand_illegal(
        self,
        connect_four: MultiAgentMctsEnv,
        vanilla_expansion: VanillaExpansion,
    ) -> None:
        root = Root(connect_four)
        vanilla_expansion.expand(env=connect_four, node=root)
        assert len(root.children) == 6
        assert 0 not in root.children

    def test_get_stats(self, expanded_root: Root) -> None:
        actions = list(range(7))
        for action, edge in expanded_root.edges.items():
            edge.visits = action  # action 0 stays unvisited
            edge.reward_sum = action / 2
        stats = expanded_root.get_stats(actions)
        total_visits = sum(actions)
        assert stats.visit_distribution == pytest.approx([action / total_visits for action in actions])
        assert sum(stats.visit_distribution) == pytest.approx(1)
        assert stats.mean_reward == pytest.approx([0, *[0.5] * 6])
        assert stats.root_value == pytest.approx(0.5)

    @pytest.mark.parametrize("connect_four", ["full_board0_p0"], indirect=["connect_four"])
    def test_get_stats_illegal_action(self, expanded_root: Root) -> None:
        for edge in expanded_root.edges.values():
            edge.visits = 1
            edge.reward_sum = 1
        stats = expanded_root.get_stats(list(range(7)))
        assert stats.visit_distribution[0] == 0
        assert stats.mean_reward[0] == 0
        assert sum(stats.visit_distribution) == pytest.approx(1)

    def test_get_stats_unvisited(self, expanded_root: Root) -> None:
        stats = expanded_root.get_stats(list(range(7)))
        assert stats.visit_distribution == [0] * 7
        assert stats.mean_reward == [0] * 7
        assert stats.root_value == 0

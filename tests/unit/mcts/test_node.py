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

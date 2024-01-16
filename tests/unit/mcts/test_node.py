import pytest
from conftest import NodeFixtures

from litrl.algo.mcts.expansion import VanillaExpansion
from litrl.algo.mcts.node import Root
from litrl.algo.mcts.typing import MultiAgentMctsEnv


class TestMCTS(NodeFixtures):
    def test_expand(
        self,
        connect_four: MultiAgentMctsEnv,
        root: Root,
        vanilla_expansion: VanillaExpansion,
    ) -> None:
        assert root.n_children == 0
        assert root.root_player_turn
        vanilla_expansion.expand(env=connect_four, node=root)
        assert root.n_children == 7
        for child in root.children.values():
            assert child.visits == 0
            assert child.reward_sum == 0
            assert not child.root_player_turn

    @pytest.mark.parametrize("connect_four", ["full_board0_p0"], indirect=True)
    def test_expand_illegal(
        self,
        connect_four: MultiAgentMctsEnv,
        root: Root,
        vanilla_expansion: VanillaExpansion,
    ) -> None:
        vanilla_expansion.expand(env=connect_four, node=root)
        assert len(root.children) == 6
        assert 0 not in root.children

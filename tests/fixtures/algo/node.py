import pytest

from litrl.algo.mcts.edge import Edge
from litrl.algo.mcts.expansion import VanillaExpansion
from litrl.algo.mcts.node import ChildNode, Root
from litrl.algo.mcts.typing import MultiAgentMctsEnv
from tests.fixtures.algo.mcts import MCTSFixtures
from tests.fixtures.env.connect_four import ConnectFourFixtures


class NodeFixtures(MCTSFixtures, ConnectFourFixtures):
    @pytest.fixture()
    def expanded_root(
        self,
        vanilla_expansion: VanillaExpansion,
        connect_four: MultiAgentMctsEnv,
    ) -> Root:
        root = Root(connect_four)
        vanilla_expansion.expand(env=root.env, node=root)
        return root

    @pytest.fixture()
    def child(self, expanded_root: Root) -> ChildNode:
        return expanded_root.children[3]

    @pytest.fixture()
    def expanded_child(
        self,
        child: ChildNode,
        vanilla_expansion: VanillaExpansion,
        connect_four: MultiAgentMctsEnv,
    ) -> ChildNode:
        vanilla_expansion.expand(env=connect_four, node=child)
        return child

    @pytest.fixture()
    def child_edge(self, expanded_child: ChildNode) -> Edge:
        return expanded_child.parent_edge

    @pytest.fixture()
    def grand_child(self, expanded_child: ChildNode) -> ChildNode:
        return expanded_child.children[3]

    @pytest.fixture()
    def unexplored_node_4(self, expanded_root: ChildNode, unexplored_action: int = 4) -> ChildNode:
        for action, edge in expanded_root.edges.items():
            if action != unexplored_action:
                edge.visits = 100
                edge.reward_sum = 100
        return expanded_root

    @pytest.fixture()
    def best_node_4(self, expanded_root: ChildNode, best_action: int = 4) -> ChildNode:
        for action, child in expanded_root.edges.items():
            child.visits = 100
            child.reward_sum = 50 if action == best_action else 49
        return expanded_root

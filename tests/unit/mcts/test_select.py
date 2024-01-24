from litrl.algo.mcts.edge import Edge
from litrl.algo.mcts.node import ChildNode, Node
from litrl.algo.mcts.select import VanillaSelection
from litrl.env.connect_four import ConnectFour
from tests.fixtures.algo.mcts import MCTSFixtures
from tests.fixtures.algo.node import NodeFixtures
from tests.fixtures.env.connect_four import ConnectFourFixtures


class TestSelect(NodeFixtures, MCTSFixtures, ConnectFourFixtures):
    def test_select_unexplored(
        self,
        vanilla_selection: VanillaSelection,
        connect_four: ConnectFour,
        unexplored_node_4: Node[Edge],
    ) -> None:
        child = vanilla_selection.select_and_step(
            env=connect_four,
            node=unexplored_node_4,
        )
        assert isinstance(child, ChildNode)
        assert child.parent_edge.visits == 0

    def test_select_best(
        self,
        vanilla_selection: VanillaSelection,
        connect_four: ConnectFour,
        best_node_4: Node[Edge],
    ) -> None:
        child = vanilla_selection.select_and_step(env=connect_four, node=best_node_4)
        assert isinstance(child, ChildNode)
        assert child.parent_edge.reward_sum == 50

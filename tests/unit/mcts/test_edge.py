from fixtures.algo.node import NodeFixtures
from litrl.algo.mcts.edge import Edge


class TestEdge(NodeFixtures):
    def test_update(self, child_edge: Edge) -> None:
        assert child_edge.visits == 0
        child_edge.update(reward=1)
        assert child_edge.visits == 1
        assert child_edge.reward_sum == 1

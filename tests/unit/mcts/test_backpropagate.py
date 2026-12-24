from litrl.algo.mcts.backpropagate import VanillaBackpropagate
from litrl.algo.mcts.node import ChildNode
from tests.fixtures.algo.node import NodeFixtures


class TestBackpropagate(
    NodeFixtures,
):
    def test_backpropagate_child_win(
        self,
        child: ChildNode,
        vanilla_backpropagate: VanillaBackpropagate,
    ) -> None:
        vanilla_backpropagate.backpropagate(node=child, reward=1, root_depth=0)
        assert child.parent.visits == 1
        assert child.parent.reward_sum == 1

    def test_backpropagate_child_lose(
        self,
        child: ChildNode,
        vanilla_backpropagate: VanillaBackpropagate,
    ) -> None:
        vanilla_backpropagate.backpropagate(node=child, reward=-1, root_depth=0)
        assert child.parent.visits == 1
        assert child.parent.reward_sum == -1

    def test_backpropagate_grandchild_win(
        self,
        grand_child: ChildNode,
        vanilla_backpropagate: VanillaBackpropagate,
    ) -> None:
        vanilla_backpropagate.backpropagate(node=grand_child, reward=1, root_depth=0)
        assert grand_child.parent.visits == 1
        assert grand_child.parent.reward_sum == -1
        child = grand_child.parent
        assert isinstance(child, ChildNode)
        assert child.parent.visits == 1
        assert child.parent.reward_sum == 1

    def test_backpropagate_grandchild_lose(
        self,
        grand_child: ChildNode,
        vanilla_backpropagate: VanillaBackpropagate,
    ) -> None:
        vanilla_backpropagate.backpropagate(node=grand_child, reward=-1, root_depth=0)
        assert grand_child.parent.visits == 1
        assert grand_child.parent.reward_sum == 1
        child = grand_child.parent
        assert isinstance(child, ChildNode)
        assert child.parent.visits == 1
        assert child.parent.reward_sum == -1

    def test_backpropagate_draw(
        self,
        grand_child: ChildNode,
        vanilla_backpropagate: VanillaBackpropagate,
    ) -> None:
        vanilla_backpropagate.backpropagate(node=grand_child, reward=0, root_depth=0)
        assert grand_child.parent.reward_sum == 0
        child = grand_child.parent
        assert isinstance(child, ChildNode)
        assert child.parent.reward_sum == 0

    def test_backpropagate_from_the_other_players_root(
        self,
        grand_child: ChildNode,
        vanilla_backpropagate: VanillaBackpropagate,
    ) -> None:
        vanilla_backpropagate.backpropagate(node=grand_child, reward=1, root_depth=1)
        assert grand_child.parent.reward_sum == 1
        child = grand_child.parent
        assert isinstance(child, ChildNode)
        assert child.parent.reward_sum == -1

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from loguru import logger

from litrl.algo.mcts.value import Minmax, Winrate

if TYPE_CHECKING:
    from litrl.algo.mcts.node import Root
    from litrl.algo.mcts.typing import MctsActionType


class RecommendStrategy(ABC):
    @abstractmethod
    def get_action(self, node: Root) -> MctsActionType:
        ...


class VanillaRecommend(RecommendStrategy):
    def get_action(self, node: Root) -> MctsActionType:
        logger.debug([(action, edge.visits) for (action, edge) in node.edges.items()])
        logger.debug(
            [
                (action, edge.reward_sum / edge.visits if edge.visits > 0 else 0)
                for (action, edge) in node.edges.items()
            ],
        )

        return max(node.edges, key=lambda action: node.edges[action].visits)


class RecommendWinrate(RecommendStrategy):
    def __init__(self) -> None:
        super().__init__()
        self.winrate = Winrate()

    def get_action(self, node: Root) -> MctsActionType:
        return max(node.edges, key=lambda action: self.winrate.value(node.edges[action]) or 0)


class RecommendMinimax(RecommendStrategy):
    def __init__(self) -> None:
        super().__init__()
        self.minmax = Minmax()
        self.fallback_recommend = VanillaRecommend()

    def get_action(self, node: Root) -> MctsActionType:
        """Pick the action for which the opponent's best play is as bad as possible."""
        optional_scores: dict[MctsActionType, float | None] = {
            action: self.minmax.value(edge) for action, edge in node.edges.items()
        }
        scores: dict[MctsActionType, float] = {a: s for a, s in optional_scores.items() if s is not None}
        if len(scores) == 0:
            return self.fallback_recommend.get_action(node)
        return max(scores, key=lambda action: scores[action])

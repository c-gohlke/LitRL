from __future__ import annotations

from dataclasses import dataclass, field

from litrl.algo.mcts.backpropagate import BackpropagateStrategy, VanillaBackpropagate
from litrl.algo.mcts.expansion import ExpansionStrategy, VanillaExpansion
from litrl.algo.mcts.recommend import RecommendStrategy, VanillaRecommend
from litrl.algo.mcts.rollout import EvaluationStrategy  # noqa: TCH001
from litrl.algo.mcts.select import SelectionStrategy, VanillaSelection


@dataclass
class MCTSConfig:
    simulations: int
    evaluation_strategy: EvaluationStrategy
    selection_strategy: SelectionStrategy = field(default_factory=VanillaSelection)
    backpropagate_strategy: BackpropagateStrategy = field(default_factory=VanillaBackpropagate)
    expansion_strategy: ExpansionStrategy = field(default_factory=VanillaExpansion)
    recommend_strategy: RecommendStrategy = field(default_factory=VanillaRecommend)

    def __str__(self) -> str:
        return f"simulations={self.simulations}, evaluation_strategy={self.evaluation_strategy!s}"

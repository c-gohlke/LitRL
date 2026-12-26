from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from litrl.algo.mcts.backpropagate import BackpropagateStrategy, VanillaBackpropagate
from litrl.algo.mcts.expansion import ExpansionStrategy, VanillaExpansion
from litrl.algo.mcts.recommend import RecommendStrategy, VanillaRecommend
from litrl.algo.mcts.rollout import EvaluationStrategy, VanillaRollout
from litrl.algo.mcts.select import SelectionStrategy, VanillaSelection
from litrl.algo.mcts.typing import MctsActionType
from litrl.common.agent import RandomMultiAgent

if TYPE_CHECKING:
    from typing_extensions import Self


@dataclass
class MCTSConfig:
    selection_strategy: SelectionStrategy
    evaluation_strategy: EvaluationStrategy
    backpropagate_strategy: BackpropagateStrategy
    expansion_strategy: ExpansionStrategy
    recommend_strategy: RecommendStrategy
    simulations: int

    def __str__(self) -> str:
        return f"simulations={self.simulations}, evaluation_strategy={self.evaluation_strategy!s}"


class MCTSConfigBuilder:
    def __init__(self) -> None:
        self._seed: int | None = None
        self._simulations = 50
        self._selection_strategy: SelectionStrategy = VanillaSelection()
        self._evaluation_strategy: EvaluationStrategy | None = None
        self._backpropagate_strategy: BackpropagateStrategy = VanillaBackpropagate()
        self._expansion_strategy: ExpansionStrategy = VanillaExpansion()
        self._recommend_strategy: RecommendStrategy = VanillaRecommend()

    def set_seed(self, seed: int) -> Self:
        self._seed = seed
        return self

    def set_evaluation_strategy(self, evaluation_strategy: EvaluationStrategy) -> Self:
        self._evaluation_strategy = evaluation_strategy
        return self

    def set_selection_strategy(self, selection_strategy: SelectionStrategy) -> Self:
        self._selection_strategy = selection_strategy
        return self

    def set_simulations(self, simulations: int) -> Self:
        self._simulations = simulations
        return self

    def build(self) -> MCTSConfig:
        if self._evaluation_strategy is None:
            if self._seed is None:
                msg = "The random rollouts need a seed: call `set_seed`, or `set_evaluation_strategy`."
                raise ValueError(msg)
            self._evaluation_strategy = VanillaRollout(
                rollout_agent=RandomMultiAgent[Any, Any, MctsActionType, Any](np.random.default_rng(seed=self._seed)),
            )
        return MCTSConfig(
            simulations=self._simulations,
            selection_strategy=self._selection_strategy,
            evaluation_strategy=self._evaluation_strategy,
            backpropagate_strategy=self._backpropagate_strategy,
            expansion_strategy=self._expansion_strategy,
            recommend_strategy=self._recommend_strategy,
        )

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
    from litrl.algo.mcts.typing import MctsActionType
    from litrl.env.typing import MultiAgentEnv
from litrl.common.agent import Agent, RandomMultiAgent


def outcome_to_value(reward: float) -> float:
    """Map a game outcome in [-1, 1] (loss, draw, win) to a value in [0, 1].

    A draw is worth 0.5 to both players, so `1 - value` is the opponent's value of the same outcome.
    """
    return (reward + 1) / 2


class EvaluationStrategy(ABC):
    @abstractmethod
    def evaluate(self, env: MultiAgentEnv[Any, Any, Any], as_player: str) -> float:
        ...


class VanillaRollout(EvaluationStrategy):
    def __init__(
        self,
        rollout_agent: Agent[MultiAgentEnv[Any, Any, Any], MctsActionType] | None = None,
    ) -> None:
        super().__init__()
        self.rollout_agent: Agent[MultiAgentEnv[Any, Any, Any], MctsActionType] = (
            rollout_agent if rollout_agent is not None else RandomMultiAgent[Any, Any, Any, Any]()
        )

    def evaluate(self, env: MultiAgentEnv[Any, Any, Any], as_player: str) -> float:
        _, reward, terminated, truncated, _ = env.last()
        while not (terminated or truncated):
            action = self.rollout_agent.get_action(env)
            env.step(action)
            _, reward, terminated, truncated, _ = env.last()

        if env.unwrapped.agent_selection != as_player:
            reward = -reward
        return outcome_to_value(reward)


class HardcodedRolloutAgent(Agent[Any, Any]):
    def __init__(self, actions: Iterator[int]) -> None:
        super().__init__()
        self.actions = actions

    def get_action(self, env: MultiAgentEnv[Any, Any, Any]) -> int:
        del env
        return next(self.actions)

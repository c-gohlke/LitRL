from typing import Any

import torch

from litrl.algo.mcts.rollout import EvaluationStrategy, outcome_to_value
from litrl.common.agent import Agent
from litrl.env.typing import MultiAgentEnv
from litrl.model.alphago.actor import Actor
from litrl.model.alphago.critic import Critic

EnvType = MultiAgentEnv[Any, int, Any]


class StochasticActor(Agent[EnvType, int]):
    def __init__(self, actor: Actor) -> None:
        self.actor = actor
        torch.manual_seed(123)

    def get_action(self, env: EnvType) -> int:
        obs = env.observe(env.agent_selection)
        mask = torch.tensor(obs["action_mask"], dtype=torch.bool)
        out = self.actor(torch.tensor(obs["observation"]).float().flatten()).flatten()
        out[~mask] = -float("inf")
        probabilities = torch.softmax(out, dim=-1)
        action = int(torch.distributions.Categorical(probabilities).sample().item())
        if not mask[action]:
            msg = "Took illegal action!"
            raise ValueError(msg)
        return action


class AlphagoEvaluator(EvaluationStrategy):
    def __init__(self, critic: Critic) -> None:
        self.critic = critic

    def evaluate(self, env: MultiAgentEnv[Any, Any, Any], as_player: str) -> float:
        _, reward, terminated, truncated, _ = env.last()
        if not (terminated or truncated):
            x = torch.tensor(env.observe(env.agent_selection)["observation"]).float().flatten()
            # The critic values the position for the player about to move, in [0, 1].
            reward = self.critic.forward(x).item()
            if env.unwrapped.agent_selection != as_player:
                reward = 1 - reward
        elif env.unwrapped.agent_selection != as_player:
            reward = outcome_to_value(-reward)
        else:
            reward = outcome_to_value(reward)
        return reward

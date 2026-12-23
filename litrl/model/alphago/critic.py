import numpy as np
import torch

from litrl.algo.mcts.typing import MultiAgentMctsEnv


class Critic(torch.nn.Module):
    def __init__(self, obs_shape: int, hidden_size: int) -> None:
        super().__init__()
        # pylint: disable=duplicate-code
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_shape, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, 1),
            torch.nn.Tanh(),
        )
        # pylint: enable=duplicate-code

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the outcome in [-1, 1] (loss to win) of an observation for the player about to move.

        This is the scale of the MCTS root value the critic is trained on.
        """
        out: torch.Tensor = self.net(x)
        return out

    def get_action(self, env: MultiAgentMctsEnv) -> int:
        scores = []
        obs = env.observe(env.agent_selection)
        for action, mask in enumerate(obs["action_mask"]):
            if mask == 0:
                scores.append(float("inf"))
                continue
            temp_env = env.copy().unwrapped
            temp_env.step(action)
            obs = temp_env.observe(temp_env.agent_selection)["observation"]
            pred_value = self.forward(torch.tensor(obs).float().flatten())
            scores.append(float(pred_value))
        return int(np.argmin(scores))

import numpy as np
import torch

from litrl.algo.mcts.typing import MultiAgentMctsEnv
from litrl.common.observation import process_obs
from litrl.model.alphago.network import mlp


class Critic(torch.nn.Module):
    def __init__(self, obs_shape: int, hidden_size: int, n_hidden_layers: int = 1) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(*mlp(obs_shape, hidden_size, n_hidden_layers, 1), torch.nn.Tanh())

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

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
            pred_value = self.forward(process_obs(obs, self.device))
            scores.append(float(pred_value))
        return int(np.argmin(scores))

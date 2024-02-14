from typing import Any

import torch

from litrl.env.typing import MultiAgentEnv


class Actor(torch.nn.Module):
    def __init__(self, obs_shape: int, hidden_size: int, n_actions: int) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_shape, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_size, n_actions),
            torch.nn.Softmax(dim=-1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out

    def get_action(self, env: MultiAgentEnv[Any, Any, Any]) -> int:
        obs = env.observe(env.agent_selection)
        mask = torch.tensor(obs["action_mask"], dtype=torch.bool)
        out = self.net(torch.tensor(obs["observation"]).float().flatten()).flatten()
        out[~mask] = -float("inf")
        action: int = out.argmax()
        if not mask[action]:
            msg = "Took illegal action!"
            raise ValueError(msg)
        return action

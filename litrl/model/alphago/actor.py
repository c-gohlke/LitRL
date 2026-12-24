from typing import Any

import torch

from litrl.common.observation import process_obs
from litrl.env.typing import MultiAgentEnv
from litrl.model.alphago.network import mlp


class Actor(torch.nn.Module):
    def __init__(self, obs_shape: int, hidden_size: int, n_actions: int, n_hidden_layers: int = 1) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(*mlp(obs_shape, hidden_size, n_hidden_layers, n_actions))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalised action logits; `CrossEntropyLoss` and the agents apply the softmax."""
        out: torch.Tensor = self.net(x)
        return out

    def get_action(self, env: MultiAgentEnv[Any, Any, Any]) -> int:
        obs = env.observe(env.agent_selection)
        mask = torch.tensor(obs["action_mask"], dtype=torch.bool)
        out = self.net(process_obs(obs["observation"], self.device)).flatten().cpu()
        out[~mask] = -float("inf")
        action = int(out.argmax().item())
        if not mask[action]:
            msg = "Took illegal action!"
            raise ValueError(msg)
        return action

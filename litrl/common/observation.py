from typing import Any

import numpy.typing as npt
import torch


def process_obs(obs: npt.NDArray[Any], device: torch.device | str | None = None) -> torch.Tensor:
    """Turn an environment observation into a batch of one flat observation, on `device` if one is given.

    The environments hand out numpy arrays, while Lightning may have put the network on a GPU.
    """
    return torch.tensor(obs.flatten(), dtype=torch.float32, device=device).unsqueeze(0)

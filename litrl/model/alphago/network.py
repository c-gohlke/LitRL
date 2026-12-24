from typing import Any

import torch


def mlp(input_size: int, hidden_size: int, n_hidden_layers: int, output_size: int) -> list[torch.nn.Module]:
    """Return the layers of a ReLU network with `n_hidden_layers` hidden-to-hidden layers.

    The count follows the SAC networks: 0 still leaves the one hidden layer between input and output.
    """
    layers: list[torch.nn.Module] = [torch.nn.Linear(input_size, hidden_size), torch.nn.ReLU()]
    for _ in range(n_hidden_layers):
        layers.extend([torch.nn.Linear(hidden_size, hidden_size), torch.nn.ReLU()])
    layers.append(torch.nn.Linear(hidden_size, output_size))
    return layers


def network_input(network: torch.nn.Module, observation: Any) -> torch.Tensor:
    """Flatten an environment observation into a tensor on the device the network was moved to.

    The environments hand out numpy arrays, while Lightning may have put the network on a GPU.
    """
    device = next(network.parameters()).device
    return torch.tensor(observation).float().flatten().to(device)

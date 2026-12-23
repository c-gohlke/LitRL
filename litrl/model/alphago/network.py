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

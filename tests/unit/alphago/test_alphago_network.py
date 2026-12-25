import pytest
import torch

from litrl.common.config import get_config
from litrl.model.alphago.actor import Actor
from litrl.model.alphago.critic import Critic
from litrl.model.alphago.model import AlphaGo
from litrl.model.make import make_model

OBS_SIZE = 6 * 7 * 2
N_ACTIONS = 7


def n_linear_layers(module: torch.nn.Module) -> int:
    return sum(isinstance(layer, torch.nn.Linear) for layer in module.modules())


@pytest.mark.parametrize("n_hidden_layers", [0, 1, 3])
def test_networks_have_the_requested_depth(n_hidden_layers: int) -> None:
    actor = Actor(obs_shape=OBS_SIZE, hidden_size=8, n_actions=N_ACTIONS, n_hidden_layers=n_hidden_layers)
    critic = Critic(obs_shape=OBS_SIZE, hidden_size=8, n_hidden_layers=n_hidden_layers)
    # input layer + hidden-to-hidden layers + output layer
    assert n_linear_layers(actor) == n_hidden_layers + 2
    assert n_linear_layers(critic) == n_hidden_layers + 2
    obs = torch.zeros(4, OBS_SIZE)
    assert actor(obs).shape == (4, N_ACTIONS)
    assert critic(obs).shape == (4, 1)


@pytest.mark.parametrize("n_hidden_layers", [1, 4])
def test_alphago_uses_configured_depth(n_hidden_layers: int) -> None:
    overrides = [f"model.cfg.n_hidden_layers={n_hidden_layers}"]
    model = make_model(get_config("connect_four", "alphago", overrides=overrides).model)
    assert isinstance(model, AlphaGo)
    assert n_linear_layers(model.actor) == n_hidden_layers + 2
    assert n_linear_layers(model.critic) == n_hidden_layers + 2


def test_default_architecture_is_unchanged() -> None:
    """The default config keeps the layout older checkpoints were saved with."""
    model = make_model(get_config("connect_four", "alphago").model)
    assert isinstance(model, AlphaGo)
    assert list(model.actor.state_dict()) == [f"net.{i}.{name}" for i in (0, 2, 4) for name in ("weight", "bias")]
    assert list(model.critic.state_dict()) == [f"net.{i}.{name}" for i in (0, 2, 4) for name in ("weight", "bias")]

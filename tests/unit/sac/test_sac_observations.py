from typing import Any

import numpy as np
import pytest
import torch
from pydantic import RootModel, ValidationError

from litrl.common.config import get_config
from litrl.model.make import make_model
from litrl.model.sac.model import Sac, init_module
from litrl.schema.model import NetworkType, SacConfigSchema

BOARD_SHAPE = (6, 7, 2)
BOARD_SIZE = 6 * 7 * 2
FRAMES_SHAPE = (4, 84, 84)
N_ACTIONS = np.int64(7)
MAX_PIXEL = 255


def test_mlp_takes_the_flattened_observation() -> None:
    net = init_module(BOARD_SHAPE, hidden_size=8, n_actions=N_ACTIONS, n_hidden_layers=1, network=NetworkType.MLP)
    first_layer = net[0]
    assert isinstance(first_layer, torch.nn.Linear)
    assert first_layer.in_features == BOARD_SIZE
    assert net(torch.zeros(1, BOARD_SIZE)).shape == (1, N_ACTIONS)


def test_cnn_takes_stacked_frames() -> None:
    net = init_module(FRAMES_SHAPE, hidden_size=8, n_actions=N_ACTIONS, n_hidden_layers=1, network=NetworkType.CNN)
    assert any(isinstance(layer, torch.nn.Conv2d) for layer in net.modules())
    assert net(torch.zeros(1, *FRAMES_SHAPE)).shape == (1, N_ACTIONS)


@pytest.mark.parametrize("n_hidden_layers", [0, 2])
def test_cnn_head_has_the_configured_size(n_hidden_layers: int) -> None:
    net = init_module(
        FRAMES_SHAPE,
        hidden_size=8,
        n_actions=N_ACTIONS,
        n_hidden_layers=n_hidden_layers,
        network=NetworkType.CNN,
    )
    head = [layer for layer in net.modules() if isinstance(layer, torch.nn.Linear)]
    assert [layer.out_features for layer in head] == [8] * (n_hidden_layers + 1) + [N_ACTIONS]


@pytest.mark.parametrize(
    ("name", "network"),
    [("sac_cartpole", NetworkType.MLP), ("sac_connect_four", NetworkType.MLP), ("sac_breakout", NetworkType.CNN)],
)
def test_env_configs_choose_their_network(name: Any, network: NetworkType) -> None:
    assert get_config(name).model.cfg.network is network


def test_network_is_required() -> None:
    fields = RootModel(get_config("sac_cartpole").model.cfg).model_dump()
    del fields["network"]
    with pytest.raises(ValidationError, match="network"):
        SacConfigSchema[Any](**fields)


@pytest.mark.parametrize("name", ["sac_connect_four", "masac_connect_four"])
def test_sac_on_connect_four_flattens_the_board(name: Any) -> None:
    model = make_model(get_config(name))
    assert isinstance(model, Sac)
    assert model.obs.shape == (1, BOARD_SIZE)
    obs = model.process_obs(np.ones(BOARD_SHAPE, dtype=np.int8))
    assert obs.max() == 1  # a board is not pixel data, it must not be scaled
    assert 0 <= model.actor.get_action(model.obs, model.mask) < N_ACTIONS
    model.teardown("fit")


def test_cnn_scales_pixels() -> None:
    model = make_model(get_config("sac_cartpole"))
    assert isinstance(model, Sac)
    # The config is frozen; only process_obs is exercised here.
    object.__setattr__(model.cfg, "network", NetworkType.CNN)
    obs = model.process_obs(np.full(FRAMES_SHAPE, MAX_PIXEL, dtype=np.uint8))
    assert obs.shape == (1, *FRAMES_SHAPE)
    assert obs.max() == 1
    model.teardown("fit")

from typing import Any

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from litrl.common.hydra import get_config
from litrl.model.sac.model import Sac, init_module

BOARD_SHAPE = (6, 7, 2)
BOARD_SIZE = 6 * 7 * 2
FRAMES_SHAPE = (4, 84, 84)
N_ACTIONS = np.int64(7)
MAX_PIXEL = 255


def test_mlp_takes_the_flattened_observation() -> None:
    net = init_module(BOARD_SHAPE, hidden_size=8, n_actions=N_ACTIONS, n_hidden_layers=1, network="mlp")
    first_layer = net[0]
    assert isinstance(first_layer, torch.nn.Linear)
    assert first_layer.in_features == BOARD_SIZE
    assert net(torch.zeros(1, BOARD_SIZE)).shape == (1, N_ACTIONS)


def test_cnn_takes_stacked_frames() -> None:
    net = init_module(FRAMES_SHAPE, hidden_size=8, n_actions=N_ACTIONS, n_hidden_layers=1, network="cnn")
    assert any(isinstance(layer, torch.nn.Conv2d) for layer in net.modules())
    assert net(torch.zeros(1, *FRAMES_SHAPE)).shape == (1, N_ACTIONS)


@pytest.mark.parametrize(("env_id", "network"), [("cartpole", "mlp"), ("connect_four", "mlp"), ("breakout", "cnn")])
def test_env_configs_choose_their_network(env_id: Any, network: str) -> None:
    assert get_config(env_id, "sac").model.cfg.network == network


def test_network_is_required() -> None:
    with pytest.raises(ValidationError, match="network"):
        get_config("cartpole", "sac", overrides=["~model.cfg.network"])


@pytest.mark.parametrize("model_id", ["sac", "masac"])
def test_sac_on_connect_four_flattens_the_board(model_id: Any) -> None:
    model = get_config("connect_four", model_id).model.instantiate()
    assert isinstance(model, Sac)
    assert model.obs.shape == (1, BOARD_SIZE)
    obs = model.process_obs(np.ones(BOARD_SHAPE, dtype=np.int8))
    assert obs.max() == 1  # a board is not pixel data, it must not be scaled
    assert 0 <= model.actor.get_action(model.obs, model.mask) < N_ACTIONS
    model.teardown("fit")


def test_cnn_scales_pixels() -> None:
    model = get_config("cartpole", "sac").model.instantiate()
    assert isinstance(model, Sac)
    object.__setattr__(model.cfg, "network", "cnn")  # the config is frozen; only process_obs is exercised here
    obs = model.process_obs(np.full(FRAMES_SHAPE, MAX_PIXEL, dtype=np.uint8))
    assert obs.shape == (1, *FRAMES_SHAPE)
    assert obs.max() == 1
    model.teardown("fit")

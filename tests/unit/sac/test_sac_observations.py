import numpy as np
import pytest
import torch

from litrl.common.hydra import get_config
from litrl.model.sac.model import Sac, init_module, is_image

BOARD_SHAPE = (6, 7, 2)
BOARD_SIZE = 6 * 7 * 2
FRAMES_SHAPE = (4, 84, 84)
N_ACTIONS = np.int64(7)
MAX_PIXEL = 255


@pytest.mark.parametrize(
    ("shape", "expected"),
    [((4,), False), (BOARD_SHAPE, False), (FRAMES_SHAPE, True), ((84, 84), False)],
)
def test_is_image(shape: tuple[int, ...], expected: bool) -> None:  # noqa: FBT001
    assert is_image(shape) is expected


def test_board_gets_a_dense_network() -> None:
    net = init_module(BOARD_SHAPE, hidden_size=8, n_actions=N_ACTIONS, n_hidden_layers=1)
    first_layer = net[0]
    assert isinstance(first_layer, torch.nn.Linear)
    assert first_layer.in_features == BOARD_SIZE
    obs = Sac.process_obs(np.ones(BOARD_SHAPE, dtype=np.int8))
    assert obs.shape == (1, BOARD_SIZE)
    assert obs.max() == 1  # a board is not pixel data, it must not be scaled
    assert net(obs).shape == (1, N_ACTIONS)


def test_frames_get_a_convolutional_network() -> None:
    net = init_module(FRAMES_SHAPE, hidden_size=8, n_actions=N_ACTIONS, n_hidden_layers=1)
    assert any(isinstance(layer, torch.nn.Conv2d) for layer in net.modules())
    obs = Sac.process_obs(np.full(FRAMES_SHAPE, MAX_PIXEL, dtype=np.uint8))
    assert obs.shape == (1, *FRAMES_SHAPE)
    assert obs.max() == 1
    assert net(obs).shape == (1, N_ACTIONS)


@pytest.mark.parametrize("model_id", ["sac", "masac"])
def test_sac_can_be_built_on_connect_four(model_id: str) -> None:
    model = get_config("connect_four", model_id).model.instantiate()  # type: ignore[arg-type]
    assert isinstance(model, Sac)
    assert model.obs.shape == (1, BOARD_SIZE)
    assert 0 <= model.actor.get_action(model.obs, model.mask) < N_ACTIONS
    model.teardown("fit")

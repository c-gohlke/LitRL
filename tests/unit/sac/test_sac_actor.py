import numpy as np
import pytest
import torch

from litrl.model.sac.model import Actor
from litrl.schema.model import NetworkType

N_ACTIONS = 7
OBS_SIZE = 84
LEGAL_ACTION = 2


@pytest.fixture()
def actor() -> Actor:
    return Actor(
        observation_shape=(OBS_SIZE,),
        n_actions=np.int64(N_ACTIONS),
        hidden_size=8,
        n_hidden_layers=1,
        network=NetworkType.MLP,
    )


@pytest.fixture()
def obs() -> torch.Tensor:
    return torch.zeros(1, OBS_SIZE)


def single_legal_action_mask() -> np.ndarray:
    mask = np.zeros(N_ACTIONS, dtype=np.int8)
    mask[LEGAL_ACTION] = 1
    return mask


@pytest.mark.parametrize("mask", [single_legal_action_mask(), torch.tensor(single_legal_action_mask())])
def test_actions_respect_mask(actor: Actor, obs: torch.Tensor, mask: np.ndarray | torch.Tensor) -> None:
    assert actor.greedy_action(obs, mask) == LEGAL_ACTION
    assert {actor.get_action(obs, mask) for _ in range(20)} == {LEGAL_ACTION}


def test_actions_without_mask(actor: Actor, obs: torch.Tensor) -> None:
    assert 0 <= actor.greedy_action(obs, None) < N_ACTIONS
    assert 0 <= actor.get_action(obs, None) < N_ACTIONS

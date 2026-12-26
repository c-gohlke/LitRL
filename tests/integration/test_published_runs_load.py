from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from litrl.common.load import MODELS, best_run_id, load
from litrl.model.typing import ModelId

if TYPE_CHECKING:
    from litrl.env.typing import GymId, PettingZooId


@pytest.mark.parametrize(
    ("env", "model"),
    [
        ("CartPole-v1", ModelId.SAC),
        ("LunarLander-v2", ModelId.SAC),
        ("ConnectFour-v3", ModelId.MASAC),
        ("ConnectFour-v3", ModelId.ALPHAGO),
    ],
)
def test_best_published_run_loads(env: GymId | PettingZooId, model: ModelId) -> None:
    """Reads the published model repository, so it needs the network."""
    assert isinstance(load(env, model, best_run_id(env, model)), MODELS[model])

from __future__ import annotations

import pytest

from litrl.common.load import MODELS, best_run_id, load
from litrl.env.typing import GymId, PettingZooId
from litrl.model.typing import ModelId


@pytest.mark.parametrize(
    ("env", "model"),
    [
        (GymId.CARTPOLE, ModelId.SAC),
        (GymId.LUNAR_LANDER, ModelId.SAC),
        (PettingZooId.CONNECT_FOUR, ModelId.MASAC),
        (PettingZooId.CONNECT_FOUR, ModelId.ALPHAGO),
    ],
)
def test_best_published_run_loads(env: GymId | PettingZooId, model: ModelId) -> None:
    """Reads the published model repository, so it needs the network."""
    assert isinstance(load(env, model, best_run_id(env, model)), MODELS[model])

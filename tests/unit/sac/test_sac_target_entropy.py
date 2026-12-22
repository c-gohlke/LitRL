import math
from typing import Any

import pytest

from litrl.common.hydra import get_config
from litrl.model.sac.model import TARGET_ENTROPY_SCALE, Sac, default_target_entropy

CARTPOLE_ACTIONS = 2


def cartpole_sac(overrides: list[str]) -> Sac[Any]:
    model = get_config("cartpole", "sac", overrides=overrides).model.instantiate()
    assert isinstance(model, Sac)
    return model


@pytest.mark.parametrize("n_actions", [2, 7, 18])
def test_default_target_entropy_is_reachable(n_actions: int) -> None:
    target = default_target_entropy(n_actions)
    assert 0 < target < math.log(n_actions)


def test_default_target_entropy_is_used() -> None:
    model = cartpole_sac(overrides=[])
    assert model.target_entropy == pytest.approx(TARGET_ENTROPY_SCALE * math.log(CARTPOLE_ACTIONS))
    model.teardown("fit")


def test_configured_zero_target_entropy_is_kept() -> None:
    model = cartpole_sac(overrides=["model.cfg.target_entropy=0"])
    assert model.target_entropy == 0
    model.teardown("fit")

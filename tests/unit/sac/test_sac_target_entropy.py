import math
from typing import Any

import pytest
from hydra.errors import HydraException
from pydantic import ValidationError

from litrl.common.hydra import get_config
from litrl.model.sac.model import Sac

CARTPOLE_ACTIONS = 2
DEFAULT_SCALE = 0.89


def cartpole_sac(overrides: list[str]) -> Sac[Any]:
    model = get_config("cartpole", "sac", overrides=overrides).model.instantiate()
    assert isinstance(model, Sac)
    return model


def test_default_target_entropy_is_reachable() -> None:
    model = cartpole_sac(overrides=[])
    assert model.target_entropy == pytest.approx(DEFAULT_SCALE * math.log(CARTPOLE_ACTIONS))
    assert 0 < model.target_entropy < math.log(CARTPOLE_ACTIONS)
    model.teardown("fit")


def test_configured_zero_scale_is_kept() -> None:
    model = cartpole_sac(overrides=["model.cfg.target_entropy_scale=0"])
    assert model.target_entropy == 0
    model.teardown("fit")


def test_target_entropy_scale_is_required() -> None:
    with pytest.raises((ValidationError, HydraException, TypeError)):
        get_config("cartpole", "sac", overrides=["~model.cfg.target_entropy_scale"])

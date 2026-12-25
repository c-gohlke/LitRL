import math
from typing import Any

import pytest
from pydantic import RootModel, ValidationError

from litrl.common.config import get_config
from litrl.model.make import make_model
from litrl.model.sac.model import Sac
from litrl.schema.model import SacConfigSchema

CARTPOLE_ACTIONS = 2
DEFAULT_SCALE = 0.89


def cartpole_sac(overrides: list[str]) -> Sac[Any]:
    model = make_model(get_config("cartpole", "sac", overrides=overrides).model)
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
    fields = RootModel(get_config("cartpole", "sac").model.cfg).model_dump()
    del fields["target_entropy_scale"]
    with pytest.raises(ValidationError, match="target_entropy_scale"):
        SacConfigSchema[Any](**fields)

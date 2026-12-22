from typing import Any

import pytest
import torch

from litrl.common.hydra import get_config
from litrl.model.alphago.model import AlphaGo
from litrl.schema.config import ConfigSchema

LEARNING_RATE = 0.0123


class TestAlphaGo:
    @pytest.fixture()
    def config_schema(self) -> ConfigSchema[Any]:
        return get_config("connect_four", "alphago", overrides=[f"model.cfg.lr={LEARNING_RATE}"])

    def test_optimizers_use_configured_learning_rate(self, config_schema: ConfigSchema[Any]) -> None:
        model = config_schema.model.instantiate()
        assert isinstance(model, AlphaGo)
        optimizers = model.configure_optimizers()
        assert isinstance(optimizers, tuple)
        assert len(optimizers) == 2
        for optimizer in optimizers:
            assert isinstance(optimizer, torch.optim.Adam)
            assert optimizer.defaults["lr"] == LEARNING_RATE

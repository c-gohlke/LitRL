from typing import Any

import pytest

from litrl.common.config import get_config
from litrl.env.make import make_env
from litrl.model.make import make_model
from litrl.model.sac.model import Sac
from litrl.schema.config import ConfigSchema


class TestConfig:
    @pytest.fixture()
    def config_schema(self) -> ConfigSchema[Any]:
        return get_config("cartpole", "sac")

    def test_make_env(self, config_schema: ConfigSchema[Any]) -> None:
        env = make_env(config_schema.model.cfg, val=False)
        val_env = make_env(config_schema.model.cfg, val=True)
        assert env.render_mode is None
        assert val_env.render_mode == "rgb_array"

    def test_make_model(self, config_schema: ConfigSchema[Any]) -> None:
        model = make_model(config_schema.model)
        assert isinstance(model, Sac)

    def test_consistent_run_id(self, config_schema: ConfigSchema[Any]) -> None:
        assert config_schema.run_id == config_schema.tags["run_id"]

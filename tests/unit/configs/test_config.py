from typing import Any

import mlflow
import pytest

from litrl.common.config import get_config
from litrl.env.make import make_env
from litrl.model.make import make_model
from litrl.model.sac.model import Sac
from litrl.schema.config import ConfigSchema


class TestConfig:
    @pytest.fixture()
    def config_schema(self) -> ConfigSchema[Any]:
        return get_config("sac_cartpole")

    def test_make_env(self, config_schema: ConfigSchema[Any]) -> None:
        env = make_env(config_schema.model.cfg, val=False)
        val_env = make_env(config_schema.model.cfg, val=True)
        assert env.render_mode is None
        assert val_env.render_mode == "rgb_array"

    def test_make_model(self, config_schema: ConfigSchema[Any]) -> None:
        model = make_model(config_schema.model)
        assert isinstance(model, Sac)

    def test_reading_the_config_starts_no_mlflow_run(self, config_schema: ConfigSchema[Any]) -> None:
        assert config_schema.tags == {"model": "sac", "env": "CartPole-v1"}
        assert mlflow.active_run() is None

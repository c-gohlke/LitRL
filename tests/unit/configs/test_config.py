from typing import Any, cast

import pytest

from litrl.common.hydra import get_config
from litrl.env.typing import SingleAgentEnv
from litrl.model.sac.model import Sac
from litrl.schema.config import ConfigSchema


class TestConfig:
    @pytest.fixture()
    def config_schema(self) -> ConfigSchema[Any]:
        return get_config("cartpole", "sac")

    def test_instantiate_env(self, config_schema: ConfigSchema[Any]) -> None:
        env = config_schema.model.cfg.env_fabric.instantiate()
        val_env = config_schema.model.cfg.val_env_fabric.instantiate()
        env = cast(SingleAgentEnv[Any, Any], env)
        val_env = cast(SingleAgentEnv[Any, Any], val_env)
        env.close()
        val_env.close()

    def test_instantiate_model(self, config_schema: ConfigSchema[Any]) -> None:
        model = config_schema.model.instantiate()
        assert isinstance(model, Sac)

    def test_consistent_run_id(self, config_schema: ConfigSchema[Any]) -> None:
        assert config_schema.run_id == config_schema.tags["run_id"]
        assert config_schema.run_id == config_schema.trainer.logger.run_id

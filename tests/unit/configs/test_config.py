
from typing import cast
from litrl.algo.sac.model import Sac
from litrl.common.schema import ConfigSchema
from litrl.env.typing import SingleAgentEnv
from conftest import HydraFixtures

class TestConfig(HydraFixtures):
    def test_instantiate_env(self, config_schema: ConfigSchema) -> None:
        env = config_schema.model.cfg.env_fabric.instantiate()
        val_env = config_schema.model.cfg.val_env_fabric.instantiate()
        env = cast(SingleAgentEnv, env)
        val_env = cast(SingleAgentEnv, val_env)

    def test_instantiate_model(self, config_schema: ConfigSchema) -> None:
        model = config_schema.model.instantiate()
        assert isinstance(model, Sac)

    def test_consistent_run_id(self, config_schema: ConfigSchema) -> None:
        assert config_schema.run_id == config_schema.tags["run_id"]
        assert config_schema.run_id == config_schema.trainer.logger.run_id

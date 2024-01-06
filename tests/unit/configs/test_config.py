from pathlib import Path
from typing import cast

import pyrootutils
import pytest
from hydra import compose, initialize
from omegaconf import DictConfig

from litrl.algo.sac.model import Sac
from litrl.common.hydra import VERSION_BASE, EnvConfig, ModelConfig, omegaconf_to_schema, register_resolvers
from litrl.common.schema import ConfigSchema
from litrl.env.typing import SingleAgentEnv


class TestConfig:
    @pytest.fixture(scope="class")
    def relative_config_path(self) -> str:
        root_path = pyrootutils.find_root().absolute()
        path = Path(__file__)
        relative_path = ""
        while not path.parent.samefile(root_path):
            path = path.parent
            relative_path += "../"
        return relative_path + "config"

    @pytest.fixture(scope="class")
    def hydra_config(
        self,
        relative_config_path: str,
        env: EnvConfig = "lunar_lander",
        model: ModelConfig = "sac",
    ) -> DictConfig:
        register_resolvers()
        with initialize(version_base=VERSION_BASE, config_path=relative_config_path):
            return compose(
                config_name="default",
                overrides=[f"model={model}", f"env={env}"],
            )

    @pytest.fixture(scope="class")
    def config_schema(self, hydra_config: DictConfig) -> ConfigSchema:
        assert isinstance(hydra_config, DictConfig)
        cfg: ConfigSchema = omegaconf_to_schema(cfg=hydra_config)
        assert isinstance(cfg, ConfigSchema)
        return cfg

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

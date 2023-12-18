from typing import cast
from lightning.pytorch.callbacks import ModelCheckpoint
import hydra
import lightning as L
from hydra.core.config_store import ConfigStore
from lightning.pytorch.loggers.mlflow import MLFlowLogger
from loguru import logger
from omegaconf import OmegaConf, DictConfig

from lightning_rl.common.schema import ModelConfigSchema, ConfigSchema
from lightning_rl.algo.sac.multiagent import MultiagentConfigSchema

cs = ConfigStore.instance()
cs.store(name="default_schema", node=ConfigSchema)
cs.store(name="model_schema", node=ModelConfigSchema, group="model")
cs.store(name="masac_schema", node=MultiagentConfigSchema, group="model")


@hydra.main(config_path="../config", config_name="default", version_base="1.3.2")
def main(cfg: ConfigSchema):
    """Main entrypoint of the project"""
    logger.info(f"config is \n{OmegaConf.to_yaml(cfg)}")
    model = hydra.utils.instantiate(cfg.model)
    trainer = hydra.utils.instantiate(cfg.trainer)
    trainer.fit(model)

if __name__ == "__main__":
    main()

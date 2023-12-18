from typing import cast
from lightning.pytorch.callbacks import ModelCheckpoint
import hydra
import lightning as L
from hydra.core.config_store import ConfigStore
from lightning.pytorch.loggers.mlflow import MLFlowLogger
from loguru import logger
from omegaconf import OmegaConf

from lightning_rl.algo.rainbow.config_schema import DQNConfigSchema
from lightning_rl.algo.sac.config_schema import SACConfigSchema

cs = ConfigStore.instance()
cs.store(name="dqn_schema", node=DQNConfigSchema)
cs.store(name="sac_schema", node=SACConfigSchema)


@hydra.main(config_path="../config", config_name="default", version_base="1.3.2")
def main(cfg: DQNConfigSchema|SACConfigSchema):
    """Main entrypoint of the project"""
    logger.info(f"config is \n{OmegaConf.to_yaml(cfg)}")
    model = hydra.utils.instantiate(cfg.model)
    trainer = hydra.utils.instantiate(cfg.trainer)
    trainer.fit(model)

if __name__ == "__main__":
    main()

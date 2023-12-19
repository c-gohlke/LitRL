import hydra
from hydra.core.config_store import ConfigStore
from loguru import logger
from omegaconf import OmegaConf
import lightning as L
from lightning_rl.algo.sac.multiagent import MultiagentConfigSchema
from lightning_rl.common.schema import ConfigSchema, ModelConfigSchema
from lightning_rl.common.mlflow import get_load_path

cs = ConfigStore.instance()
cs.store(name="default_schema", node=ConfigSchema)
cs.store(name="model_schema", node=ModelConfigSchema, group="model")
cs.store(name="masac_schema", node=MultiagentConfigSchema, group="model")

@hydra.main(config_path="../config", config_name="default", version_base="1.3.2")
def main(cfg: ConfigSchema):
    """Main entrypoint of the project"""
    OmegaConf.resolve(cfg)
    logger.info(f"config is \n{OmegaConf.to_yaml(cfg)}")
    load_path = get_load_path(cfg.tags)
    model: L.LightningModule = hydra.utils.instantiate(cfg.model)
    trainer: L.Trainer = hydra.utils.instantiate(cfg.trainer)
    trainer.fit(model, ckpt_path=load_path)

if __name__ == "__main__":
    main()

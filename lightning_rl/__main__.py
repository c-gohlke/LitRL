import hydra
from hydra.core.config_store import ConfigStore
from loguru import logger
from omegaconf import OmegaConf
import lightning as L
from lightning_rl.algo.sac.multiagent import MultiagentConfigSchema
from lightning_rl.common.schema import ConfigSchema, ModelConfigSchema, ModelSchema
from lightning_rl.common.mlflow import get_load_path
from pathlib import Path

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
    model = build_model(cfg.model, load_path)
    trainer: L.Trainer = hydra.utils.instantiate(cfg.trainer)
    trainer.fit(model, ckpt_path=load_path)

def build_model(model_config: ModelSchema, load_path: Path)->L.LightningModule:
    if load_path is None:
        return hydra.utils.instantiate(model_config)
    logger.info(f"Loading model from {load_path}")
    model_class: type[L.LightningModule] =  hydra.utils.get_class(model_config._target_)
    return model_class.load_from_checkpoint(load_path)

if __name__ == "__main__":
    main()

import hydra
from loguru import logger
from omegaconf import OmegaConf, DictConfig
import lightning as L
from lightning_rl.common.schema import ConfigSchema
from lightning_rl.common.mlflow import get_load_path

@hydra.main(config_path="../config", config_name="default", version_base="1.3.2")
def main(cfg: DictConfig):
    """Main entrypoint of the project"""
    OmegaConf.resolve(cfg)
    logger.info(f"config is \n{OmegaConf.to_yaml(cfg)}")
    cfg: ConfigSchema = ConfigSchema(**OmegaConf.to_container(cfg))
    load_path = get_load_path(cfg.tags, cfg.load)
    model = cfg.model.instantiate()
    trainer = cfg.trainer.instantiate()
    trainer.fit(model, ckpt_path=load_path)

if __name__ == "__main__":
    main()

from pathlib import Path
from lightning import LightningModule, Trainer
from litrl.common.mlflow import get_load_path
from litrl.common.schema import ConfigSchema


def train(cfg: ConfigSchema)->None:
    load_path: Path | None = get_load_path(tags=cfg.tags, load=cfg.load_path)
    model: LightningModule = cfg.model.instantiate()
    trainer: Trainer = cfg.trainer.instantiate()
    trainer.fit(
        model=model,
        ckpt_path=str(load_path) if load_path is not None else None,
    )
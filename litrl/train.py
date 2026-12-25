from __future__ import annotations

from typing import TYPE_CHECKING

import mlflow
from lightning import Trainer

from litrl.common.huggingface import HuggingfaceCallback
from litrl.common.logger import LitRLLogger
from litrl.common.mlflow import get_load_path
from litrl.model.make import make_model

if TYPE_CHECKING:
    from pathlib import Path

    from litrl.env.typing import EnvType
    from litrl.schema.config import ConfigSchema
    from litrl.schema.trainer import TrainerSchema


def make_trainer(cfg: TrainerSchema, tags: dict[str, str]) -> Trainer:
    return Trainer(
        log_every_n_steps=cfg.log_every_n_steps,
        limit_train_batches=cfg.limit_train_batches,
        max_epochs=cfg.max_epochs,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        logger=LitRLLogger(tags=tags, save_dir=cfg.logger.save_dir, log_model=cfg.logger.log_model),
        callbacks=[HuggingfaceCallback(mode=callback.mode, monitor=callback.monitor) for callback in cfg.callbacks],
    )


def run_tags(cfg: ConfigSchema[EnvType]) -> dict[str, str]:
    """Tag the run with the model and the env it trains, next to the tags of the config."""
    return {"model": cfg.model.id, "env": cfg.model.cfg.env_id, **cfg.tags}


def train(cfg: ConfigSchema[EnvType]) -> None:
    tags = run_tags(cfg)
    mlflow.set_tracking_uri(cfg.trainer.logger.save_dir)  # where `load_path: latest` looks for earlier runs
    load_path: Path | None = get_load_path(tags=tags, load=cfg.load_path)
    trainer = make_trainer(cfg.trainer, tags)
    trainer.fit(
        model=make_model(cfg.model),
        ckpt_path=str(load_path) if load_path is not None else None,
    )

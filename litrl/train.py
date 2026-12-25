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


def make_trainer(cfg: ConfigSchema[EnvType]) -> Trainer:
    return Trainer(
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        limit_train_batches=cfg.trainer.limit_train_batches,
        max_epochs=cfg.trainer.max_epochs,
        num_sanity_val_steps=cfg.trainer.num_sanity_val_steps,
        logger=LitRLLogger(
            tags=cfg.tags,
            save_dir=cfg.trainer.logger.save_dir,
            log_model=cfg.trainer.logger.log_model,
        ),
        callbacks=[
            HuggingfaceCallback(mode=callback.mode, monitor=callback.monitor) for callback in cfg.trainer.callbacks
        ],
    )


def train(cfg: ConfigSchema[EnvType]) -> None:
    mlflow.set_tracking_uri(cfg.trainer.logger.save_dir)  # where `load_path: latest` looks for earlier runs
    load_path: Path | None = get_load_path(tags=cfg.tags, load=cfg.load_path)
    trainer = make_trainer(cfg)
    trainer.fit(
        model=make_model(cfg.model),
        ckpt_path=str(load_path) if load_path is not None else None,
    )

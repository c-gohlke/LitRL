from __future__ import annotations

import dataclasses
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
    settings = dataclasses.asdict(cfg)
    settings["logger"] = LitRLLogger(tags=tags, **settings["logger"])
    settings["callbacks"] = [HuggingfaceCallback(**callback) for callback in settings["callbacks"]]
    return Trainer(**settings)


def run_tags(cfg: ConfigSchema[EnvType]) -> dict[str, str]:
    """Tag the run with the model and the env it trains, next to the tags of the config."""
    return {"model": cfg.model.id.value, "env": cfg.env.id.value, **cfg.tags}


def train(cfg: ConfigSchema[EnvType]) -> None:
    tags = run_tags(cfg)
    mlflow.set_tracking_uri(cfg.trainer.logger.save_dir)  # where `load_path: latest` looks for earlier runs
    load_path: Path | None = get_load_path(tags=tags, load=cfg.load_path)
    trainer = make_trainer(cfg.trainer, tags)
    trainer.fit(
        model=make_model(cfg),
        ckpt_path=str(load_path) if load_path is not None else None,
        # The checkpoint is one of our own runs; it holds the pickled config next to the weights.
        weights_only=False,
    )

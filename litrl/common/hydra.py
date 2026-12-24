from __future__ import annotations

import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from litrl.common.mlflow import get_mlflow_run_id

if TYPE_CHECKING:
    from litrl.env.typing import ConfigEnvId
    from litrl.model.base_module import ConfigModelId
from litrl.schema.config import ConfigSchema

VERSION_BASE: str = "1.3.2"
CONFIG_DIR = Path(__file__).parents[1].joinpath("config")  # shipped inside the package


def register_resolvers() -> None:
    if not OmegaConf.has_resolver("uuid"):
        OmegaConf.register_new_resolver(
            name="uuid",
            resolver=lambda _: str(uuid.uuid4()),
        )

    if not OmegaConf.has_resolver("mlflow"):
        OmegaConf.register_new_resolver(
            name="mlflow",
            resolver=lambda run_id: get_mlflow_run_id(run_id),
        )


def omegaconf_to_schema(cfg: DictConfig) -> ConfigSchema[Any]:
    OmegaConf.resolve(cfg)
    logger.info(f"config is \n{OmegaConf.to_yaml(cfg)}")
    return ConfigSchema(**OmegaConf.to_container(cfg))  # type: ignore[arg-type]


def get_config(
    env: ConfigEnvId,
    model: ConfigModelId,
    overrides: list[str] | None = None,
) -> ConfigSchema[Any]:
    if overrides is None:
        overrides = []
    register_resolvers()
    with initialize_config_dir(version_base=VERSION_BASE, config_dir=str(CONFIG_DIR)):
        dict_config = compose(
            config_name="default",
            overrides=[f"model={model}", f"env={env}", *overrides],
        )
    return omegaconf_to_schema(cfg=dict_config)

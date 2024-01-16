import uuid
from pathlib import Path
from typing import Any

import hydra
import mlflow
import pyrootutils
from hydra import compose, initialize
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from litrl.algo.base_module import AlgoId
from litrl.common.mlflow import get_mlflow_run_id
from litrl.env.typing import EnvId
from litrl.schema.config import ConfigSchema

VERSION_BASE: str = "1.3.2"


def register_resolvers() -> None:
    mlflow.set_tracking_uri("./temp/mlruns/")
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


def get_omegaconf(overrides: list[str] | None) -> DictConfig:
    with hydra.initialize_config_dir(
        config_dir=str(Path("config").absolute()),
        version_base=VERSION_BASE,
    ):
        return hydra.compose(config_name="default", overrides=overrides)


def omegaconf_to_schema(cfg: DictConfig) -> ConfigSchema[Any]:
    OmegaConf.resolve(cfg)
    logger.info(f"config is \n{OmegaConf.to_yaml(cfg)}")
    return ConfigSchema(**OmegaConf.to_container(cfg))  # type: ignore[arg-type]


def get_config(
    env: EnvId,
    algo: AlgoId,
    overrides: list[str] | None = None,
) -> ConfigSchema[Any]:
    if overrides is None:
        overrides = []
    root_path = pyrootutils.find_root().absolute()
    path = Path(__file__)
    relative_path = ""
    while not path.parent.samefile(root_path):
        path = path.parent
        relative_path += "../"
    relative_path += "config"

    register_resolvers()
    with initialize(version_base=VERSION_BASE, config_path=relative_path):
        dict_config = compose(
            config_name="default",
            overrides=[f"algo={algo}", f"env={env}", *overrides],
        )
    return omegaconf_to_schema(cfg=dict_config)

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from loguru import logger
from pydantic_settings import SettingsConfigDict

from litrl.schema.config import ConfigSchema

if TYPE_CHECKING:
    from litrl.env.typing import ConfigEnvId
    from litrl.model.typing import ConfigModelId

CONFIG_DIR = Path(__file__).parents[1].joinpath("config")  # shipped inside the package
CONFIG_GROUPS = {"env": "cartpole", "model": "sac"}  # the config file `python -m litrl` reads from each directory


def parse_overrides(overrides: list[str]) -> dict[str, Any]:
    """Turn `a.b=value` strings into the nested dict they set; each value is read as YAML."""
    parsed: dict[str, Any] = {}
    for override in overrides:
        dotted_key, _, value = override.partition("=")
        *parents, key = dotted_key.split(".")
        node = parsed
        for parent in parents:
            node = node.setdefault(parent, {})
        node[key] = yaml.safe_load(value)
    return parsed


def get_config(
    env: ConfigEnvId,
    model: ConfigModelId,
    overrides: list[str] | None = None,
) -> ConfigSchema[Any]:
    class Config(ConfigSchema[Any]):
        # Later files win over earlier ones.
        model_config = SettingsConfigDict(
            yaml_file=[
                CONFIG_DIR.joinpath("default.yaml"),
                CONFIG_DIR.joinpath("env", "default.yaml"),
                CONFIG_DIR.joinpath("env", f"{env}.yaml"),
                CONFIG_DIR.joinpath("model", f"{model}.yaml"),
            ],
        )

    cfg = Config(**parse_overrides(overrides or []))
    logger.info(f"config is \n{yaml.safe_dump(cfg.model_dump(mode='json'))}")
    return cfg


def get_config_from_args(args: list[str]) -> ConfigSchema[Any]:
    """Read command line arguments: `env=` and `model=` choose config files, the others are overrides."""
    groups = dict(CONFIG_GROUPS)
    overrides = []
    for arg in args:
        key, _, value = arg.partition("=")
        if key in groups:
            groups[key] = value
        else:
            overrides.append(arg)
    return get_config(groups["env"], groups["model"], overrides)  # type: ignore[arg-type]  # ids come from the user

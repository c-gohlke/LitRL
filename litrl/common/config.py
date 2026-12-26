from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from loguru import logger
from pydantic_settings import SettingsConfigDict

from litrl.schema.config import ConfigSchema

CONFIG_DIR = Path(__file__).parents[1].joinpath("config")  # shipped inside the package
ConfigId = Literal[
    "sac_cartpole",
    "sac_lunar_lander",
    "sac_breakout",
    "sac_unit_commitment",
    "sac_connect_four",
    "masac_connect_four",
    "alphago_connect_four",
]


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


def get_config(name: ConfigId, overrides: list[str] | None = None) -> ConfigSchema[Any]:
    """Read `litrl/config/<name>.yaml` and apply `a.b=value` overrides on top of it."""

    class Config(ConfigSchema[Any]):
        model_config = SettingsConfigDict(yaml_file=CONFIG_DIR.joinpath(f"{name}.yaml"))

    cfg = Config(**parse_overrides(overrides or []))
    logger.info(f"config is \n{yaml.safe_dump(cfg.model_dump(mode='json'))}")
    return cfg

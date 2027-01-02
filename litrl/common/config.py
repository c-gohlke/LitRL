from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from litrl.schema.config import ConfigSchema
from litrl.schema.unit_commitment import UnitCommitmentEnvSchema

CONFIG_DIR = Path(__file__).parents[1].joinpath("config")  # shipped inside the package


class ConfigId(Enum):
    """A shipped config, by the name of its file in `litrl/config`."""

    SAC_CARTPOLE = "sac_cartpole"
    SAC_LUNAR_LANDER = "sac_lunar_lander"
    SAC_BREAKOUT = "sac_breakout"
    SAC_CONNECT_FOUR = "sac_connect_four"
    MASAC_CONNECT_FOUR = "masac_connect_four"
    EXPERT_ITERATION_CONNECT_FOUR = "expert_iteration_connect_four"


def apply_overrides(fields: dict[str, Any], overrides: list[str]) -> None:
    """Set each `a.b=value` in the nested `fields`: the value is read as YAML and replaces what `a.b` held."""
    for override in overrides:
        dotted_key, separator, value = override.partition("=")
        if not separator:
            msg = f"Override '{override}' sets no value: write it as a.b=value"
            raise ValueError(msg)
        *parents, key = dotted_key.split(".")
        node = fields
        for parent in parents:
            if not isinstance(node.get(parent), dict):
                node[parent] = {}
            node = node[parent]
        node[key] = yaml.safe_load(value)


def get_config(name: ConfigId, overrides: list[str] | None = None) -> ConfigSchema[Any]:
    """Read `litrl/config/<name>.yaml` and apply `a.b=value` overrides on top of it."""
    with CONFIG_DIR.joinpath(f"{name.value}.yaml").open() as file:
        fields = yaml.safe_load(file)
    apply_overrides(fields, overrides or [])
    cfg = ConfigSchema[Any](**fields)
    logger.info(f"config is \n{yaml.safe_dump(cfg.model_dump(mode='json'))}")
    return cfg


def get_unit_commitment_config() -> UnitCommitmentEnvSchema:
    """Read `litrl/config/env/unit_commitment.yaml`."""
    with CONFIG_DIR.joinpath("env", "unit_commitment.yaml").open() as file:
        return UnitCommitmentEnvSchema(**yaml.safe_load(file))

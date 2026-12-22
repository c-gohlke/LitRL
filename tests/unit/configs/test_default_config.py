from __future__ import annotations

from typing import get_args

import pyrootutils
import pytest
from hydra import compose, initialize_config_dir

from litrl.common.hydra import VERSION_BASE, omegaconf_to_schema, register_resolvers
from litrl.env.typing import ConfigEnvId
from litrl.model.base_module import ConfigModelId
from litrl.model.sac.model import Sac

CONFIG_DIR = pyrootutils.find_root().joinpath("config")


def test_default_config_trains_sac_on_cartpole() -> None:
    """`python -m litrl` without overrides must compose a complete config."""
    register_resolvers()
    with initialize_config_dir(version_base=VERSION_BASE, config_dir=str(CONFIG_DIR)):
        config = omegaconf_to_schema(compose(config_name="default"))
    assert config.model.cfg.env_id == "CartPole-v1"
    assert isinstance(config.model.instantiate(), Sac)


@pytest.mark.parametrize(
    ("group", "ids"),
    [("model", get_args(ConfigModelId)), ("env", get_args(ConfigEnvId))],
)
def test_config_ids_match_config_files(group: str, ids: tuple[str, ...]) -> None:
    config_files = {path.stem for path in CONFIG_DIR.joinpath(group).glob("*.yaml")} - {"default"}
    assert set(ids) == config_files

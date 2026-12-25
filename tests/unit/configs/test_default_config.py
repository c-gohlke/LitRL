from __future__ import annotations

from typing import get_args

import pytest

from litrl.common.config import CONFIG_DIR, get_config_from_args
from litrl.env.typing import ConfigEnvId
from litrl.model.make import make_model
from litrl.model.sac.model import Sac
from litrl.model.typing import ConfigModelId


def test_default_config_trains_sac_on_cartpole() -> None:
    """`python -m litrl` without arguments must read a complete config."""
    config = get_config_from_args([])
    assert config.model.cfg.env_id == "CartPole-v1"
    assert isinstance(make_model(config.model), Sac)


def test_arguments_choose_config_files_and_override_them() -> None:
    config = get_config_from_args(["env=connect_four", "model=masac", "model.cfg.lr=0.5", "trainer.callbacks=[]"])
    assert config.model.cfg.env_id == "ConnectFour-v3"
    assert config.tags["model"] == "masac"
    assert config.model.cfg.lr == 0.5
    assert config.model.cfg.hidden_size == 64
    assert config.trainer.callbacks == []


@pytest.mark.parametrize(
    ("group", "ids"),
    [("model", get_args(ConfigModelId)), ("env", get_args(ConfigEnvId))],
)
def test_config_ids_match_config_files(group: str, ids: tuple[str, ...]) -> None:
    config_files = {path.stem for path in CONFIG_DIR.joinpath(group).glob("*.yaml")} - {"default"}
    assert set(ids) == config_files

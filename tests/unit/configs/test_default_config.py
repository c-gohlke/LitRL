from __future__ import annotations

from typing import get_args

import pytest

from litrl.common.config import CONFIG_DIR, ConfigId, get_config


def test_config_ids_match_config_files() -> None:
    assert set(get_args(ConfigId)) == {path.stem for path in CONFIG_DIR.glob("*.yaml")}


@pytest.mark.parametrize("name", get_args(ConfigId))
def test_config_file_is_complete(name: ConfigId) -> None:
    model_id, _, _ = name.partition("_")
    assert get_config(name).model.id == model_id


def test_overrides_change_the_values_of_the_file() -> None:
    config = get_config("masac_connect_four", overrides=["model.cfg.lr=0.5", "trainer.callbacks=[]"])
    assert config.model.cfg.env_id == "ConnectFour-v3"
    assert config.tags["model"] == "masac"
    assert config.model.cfg.lr == 0.5
    assert config.model.cfg.hidden_size == 64
    assert config.trainer.callbacks == []

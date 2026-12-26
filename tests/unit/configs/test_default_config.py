from __future__ import annotations

from typing import get_args

import pytest
import yaml

from litrl.common.config import CONFIG_DIR, ConfigId, get_config
from litrl.env.typing import PettingZooId
from litrl.train import run_tags


def test_config_ids_match_config_files() -> None:
    assert set(get_args(ConfigId)) == {path.stem for path in CONFIG_DIR.glob("*.yaml")}


@pytest.mark.parametrize("name", get_args(ConfigId))
def test_config_file_is_complete(name: ConfigId) -> None:
    model_id, _, _ = name.partition("_")
    assert get_config(name).model.id.value == model_id


@pytest.mark.parametrize("name", get_args(ConfigId))
def test_env_and_model_are_dumped_as_written_in_the_file(name: ConfigId) -> None:
    written = yaml.safe_load(CONFIG_DIR.joinpath(f"{name}.yaml").read_text())
    dumped = get_config(name).model_dump(mode="json")
    assert (dumped["env"], dumped["model"]) == (written["env"], written["model"])


def test_overrides_change_the_values_of_the_file() -> None:
    overrides = ["model.cfg.lr=0.5", "trainer.callbacks=[]", "tags.note=test"]
    config = get_config("masac_connect_four", overrides=overrides)
    assert config.env.id is PettingZooId.CONNECT_FOUR
    assert run_tags(config) == {"model": "masac", "env": "ConnectFour-v3", "note": "test"}
    assert config.model.cfg.lr == 0.5
    assert config.model.cfg.hidden_size == 64
    assert config.trainer.callbacks == []

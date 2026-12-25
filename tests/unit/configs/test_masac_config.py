import pytest
from pydantic import ValidationError

from litrl.common.config import ConfigId, get_config
from litrl.model.make import make_model
from litrl.schema.model import AlphaGoConfigSchema, MultiagentConfigSchema, SacConfigSchema

UPDATE_OPPONENT_SCORE = 0.5


def test_masac_config_is_accepted() -> None:
    cfg = get_config("masac_connect_four").model.cfg
    assert isinstance(cfg, MultiagentConfigSchema)
    assert cfg.update_opponent_score == UPDATE_OPPONENT_SCORE


def test_sac_config_has_the_sac_schema() -> None:
    cfg = get_config("sac_cartpole").model.cfg
    assert type(cfg) is SacConfigSchema


def test_alphago_config_has_the_alphago_schema() -> None:
    cfg = get_config("alphago_connect_four").model.cfg
    assert isinstance(cfg, AlphaGoConfigSchema)
    assert cfg.dataset is None


def test_sac_setting_is_rejected_for_alphago() -> None:
    with pytest.raises(ValidationError):
        get_config("alphago_connect_four", overrides=["model.cfg.tau=0.005"])


@pytest.mark.parametrize("setting", ["gamma", "tau", "epsilon"])
def test_sac_setting_cannot_be_left_empty(setting: str) -> None:
    with pytest.raises(ValidationError):
        get_config("sac_cartpole", overrides=[f"model.cfg.{setting}=null"])


@pytest.mark.parametrize("name", ["sac_connect_four", "masac_connect_four"])
def test_unknown_model_key_is_rejected(name: ConfigId) -> None:
    with pytest.raises(ValidationError):
        get_config(name, overrides=["model.cfg.not_a_setting=1"])


def test_model_id_must_match_its_config() -> None:
    config = get_config("alphago_connect_four", overrides=["model.id=masac"])
    with pytest.raises(TypeError, match="masac cannot be built from a AlphaGoConfigSchema"):
        make_model(config)

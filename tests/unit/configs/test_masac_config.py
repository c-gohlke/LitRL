import pytest
from pydantic import ValidationError

from litrl.common.hydra import get_config
from litrl.schema.model import AlphaGoConfigSchema, MultiagentConfigSchema, SacConfigSchema

UPDATE_OPPONENT_SCORE = 0.5


def test_masac_config_is_accepted() -> None:
    cfg = get_config("connect_four", "masac").model.cfg
    assert isinstance(cfg, MultiagentConfigSchema)
    assert cfg.update_opponent_score == UPDATE_OPPONENT_SCORE


def test_sac_config_has_the_sac_schema() -> None:
    cfg = get_config("cartpole", "sac").model.cfg
    assert type(cfg) is SacConfigSchema


def test_alphago_config_has_the_alphago_schema() -> None:
    cfg = get_config("connect_four", "alphago").model.cfg
    assert isinstance(cfg, AlphaGoConfigSchema)
    assert cfg.dataset is None


def test_sac_setting_is_rejected_for_alphago() -> None:
    with pytest.raises(ValidationError):
        get_config("connect_four", "alphago", overrides=["+model.cfg.tau=0.005"])


@pytest.mark.parametrize("model", ["sac", "masac"])
def test_unknown_model_key_is_rejected(model: str) -> None:
    with pytest.raises(ValidationError):
        get_config("connect_four", model, overrides=["+model.cfg.not_a_setting=1"])  # type: ignore[arg-type]

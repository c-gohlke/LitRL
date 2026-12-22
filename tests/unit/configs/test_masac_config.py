import pytest
from pydantic import ValidationError

from litrl.common.hydra import get_config
from litrl.schema.model import ModelConfigSchema, MultiagentConfigSchema

UPDATE_OPPONENT_SCORE = 0.5


def test_masac_config_is_accepted() -> None:
    cfg = get_config("connect_four", "masac").model.cfg
    assert isinstance(cfg, MultiagentConfigSchema)
    assert cfg.update_opponent_score == UPDATE_OPPONENT_SCORE


def test_sac_config_keeps_the_base_schema() -> None:
    cfg = get_config("cartpole", "sac").model.cfg
    assert type(cfg) is ModelConfigSchema


@pytest.mark.parametrize("model", ["sac", "masac"])
def test_unknown_model_key_is_rejected(model: str) -> None:
    with pytest.raises(ValidationError):
        get_config("connect_four", model, overrides=["+model.cfg.not_a_setting=1"])  # type: ignore[arg-type]

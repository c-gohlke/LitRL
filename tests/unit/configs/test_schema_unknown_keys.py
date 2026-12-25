import pytest
from pydantic import ValidationError

from litrl.common.config import get_config

SIMULATIONS = 500


@pytest.mark.parametrize(
    "override",
    [
        "trainer.acelerator=gpu",
        "trainer.logger.experiment=test",
        "trainer.callbacks=[{_target_: litrl.common.huggingface.HuggingfaceCallback, patience: 3}]",
        "model.cfg.env_fabric.render_fps=30",
        "model.cfg.val_env_fabric.opponent.cfg.depth=3",
    ],
)
def test_unknown_key_is_rejected(override: str) -> None:
    """A mistyped or unsupported key must fail loudly instead of being dropped."""
    with pytest.raises(ValidationError, match="Unexpected keyword argument"):
        get_config("connect_four", "alphago", overrides=[override])


def test_declared_keys_reach_the_schema() -> None:
    config = get_config("connect_four", "alphago", overrides=["model.cfg.val_env_fabric.render_each_n_episodes=4"])
    callback = config.trainer.callbacks[0]
    assert (callback.mode, callback.monitor) == ("max", "val_reward")
    val_env = config.model.cfg.val_env_fabric
    assert val_env.render_each_n_episodes == 4
    assert val_env.opponent is not None
    assert val_env.opponent.cfg.simulations == SIMULATIONS  # type: ignore[union-attr]

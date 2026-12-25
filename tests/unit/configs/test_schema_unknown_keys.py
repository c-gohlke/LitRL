import pytest
from pydantic import ValidationError

from litrl.common.config import get_config
from litrl.schema.agent import MCTSOpponentSchema, OpponentAgent

SIMULATIONS = 500


@pytest.mark.parametrize(
    "override",
    [
        "trainer.acelerator=gpu",
        "trainer.logger.experiment=test",
        "trainer.callbacks=[{mode: max, monitor: val_reward, patience: 3}]",
        "model.cfg.render_fps=30",
        "model.cfg.val_opponent.depth=3",
    ],
)
def test_unknown_key_is_rejected(override: str) -> None:
    """A mistyped or unsupported key must fail loudly instead of being dropped."""
    with pytest.raises(ValidationError, match="Unexpected keyword argument"):
        get_config("alphago_connect_four", overrides=[override])


def test_declared_keys_reach_the_schema() -> None:
    config = get_config("alphago_connect_four", overrides=["model.cfg.render_each_n_episodes=4"])
    callback = config.trainer.callbacks[0]
    assert (callback.mode, callback.monitor) == ("max", "val_reward")
    assert config.model.cfg.render_each_n_episodes == 4
    assert config.model.cfg.val_opponent == MCTSOpponentSchema(agent=OpponentAgent.MCTS, simulations=SIMULATIONS)

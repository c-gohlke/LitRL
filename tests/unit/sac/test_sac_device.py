import os

import pytest
import torch
from lightning import Trainer

from litrl import make_multiagent
from litrl.common.config import get_config
from litrl.env.typing import PettingZooId
from litrl.model.make import make_model
from litrl.model.sac.agents import SacStochasticAgent
from litrl.model.sac.masac import MaSac
from litrl.model.sac.model import Sac


def accelerator() -> str | None:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


# GitHub's runners have no usable accelerator (MPS on the macOS runners runs out of memory).
@pytest.mark.skipif(accelerator() is None or "CI" in os.environ, reason="needs a GPU")
def test_sac_trains_and_validates_on_an_accelerator() -> None:
    overrides = ["model.cfg.warm_start_steps=50", "model.cfg.buffer.batch_size=16"]
    model = make_model(get_config("sac_cartpole", overrides=overrides))
    assert isinstance(model, Sac)
    trainer = Trainer(
        accelerator=accelerator() or "cpu",
        max_epochs=1,
        limit_train_batches=20,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(model)
    assert trainer.state.finished


@pytest.mark.skipif(accelerator() is None or "CI" in os.environ, reason="needs a GPU")
def test_self_play_opponent_plays_with_an_actor_on_an_accelerator() -> None:
    model = make_model(get_config("masac_connect_four"))
    assert isinstance(model, MaSac)
    model.to(accelerator() or "cpu")
    model.update_actor(model.env)
    opponent = model.get_opponent(model.env)
    assert isinstance(opponent, SacStochasticAgent)

    env = make_multiagent(PettingZooId.CONNECT_FOUR)
    env.reset(seed=123)
    action = opponent.get_action(env)
    assert env.observe(env.agent_selection)["action_mask"][action] == 1

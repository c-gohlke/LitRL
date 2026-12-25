from typing import Any

import numpy as np
import pytest
import torch
from lightning import Trainer
from torch.distributions import Categorical

from litrl.common.config import get_config
from litrl.model.make import make_model
from litrl.model.sac.model import Actor, Sac
from litrl.schema.model import NetworkType

N_ACTIONS = 7
OBS_SIZE = 84
BATCH_SIZE = 4
FULL_COLUMN = 3


def test_masked_logits_handle_batches() -> None:
    actor = Actor((OBS_SIZE,), np.int64(N_ACTIONS), hidden_size=8, n_hidden_layers=1, network=NetworkType.MLP)
    mask = torch.ones((BATCH_SIZE, N_ACTIONS), dtype=torch.int8)
    mask[:, FULL_COLUMN] = 0
    logits = actor.masked_logits(torch.rand((BATCH_SIZE, OBS_SIZE)), mask)
    assert logits.shape == (BATCH_SIZE, N_ACTIONS)
    probs = Categorical(logits=logits).probs
    assert torch.all(probs[:, FULL_COLUMN] == 0)
    assert torch.allclose(probs.sum(dim=1), torch.ones(BATCH_SIZE))


def test_masked_logits_without_a_mask_are_unchanged() -> None:
    actor = Actor((OBS_SIZE,), np.int64(N_ACTIONS), hidden_size=8, n_hidden_layers=1, network=NetworkType.MLP)
    obs = torch.rand((BATCH_SIZE, OBS_SIZE))
    assert torch.equal(actor.masked_logits(obs, None), actor(obs))


def test_experience_stores_the_mask_of_both_states() -> None:
    model = make_model(get_config("connect_four", "sac").model)
    assert isinstance(model, Sac)
    mask = torch.tensor(model.mask)
    model.experience_step(np.int64(0))
    experience = model.buffer[0]
    assert torch.equal(experience["mask"], mask)
    assert experience["next_mask"].shape == (N_ACTIONS,)
    assert torch.equal(experience["next_mask"], torch.tensor(model.mask))
    model.teardown("fit")


@pytest.mark.parametrize("env_id", ["connect_four", "cartpole"])
def test_sac_trains_with_and_without_masks(env_id: Any) -> None:
    model = make_model(get_config(env_id, "sac", overrides=["model.cfg.warm_start_steps=50"]).model)
    trainer = Trainer(
        max_epochs=1,
        limit_train_batches=5,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        accelerator="cpu",
    )
    trainer.fit(model)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())

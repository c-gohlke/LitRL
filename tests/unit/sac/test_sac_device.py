import os

import pytest
import torch
from lightning import Trainer

from litrl.common.hydra import get_config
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
    model = get_config("cartpole", "sac", overrides=overrides).model.instantiate()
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

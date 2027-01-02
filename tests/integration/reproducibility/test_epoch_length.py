from pathlib import Path
from typing import Any

import pytest
from lightning import Trainer

from litrl.common.config import ConfigId, get_config
from litrl.common.huggingface import HuggingfaceCallback
from litrl.common.logger import LitRLLogger
from litrl.model.base_module import LitRLModule
from litrl.model.make import make_model
from litrl.schema.callback import CheckpointMode, Metric

WARM_START_STEPS = 8
STEPS_PER_EPOCH = 20  # more than the replay buffer holds when training starts
OVERRIDES = [
    f"model.cfg.warm_start_steps={WARM_START_STEPS}",
    "model.cfg.buffer.batch_size=4",
    "model.cfg.val_episodes=1",
]
RUNS = [
    pytest.param(ConfigId.SAC_CARTPOLE, OVERRIDES, id="sac"),
    pytest.param(ConfigId.MASAC_CONNECT_FOUR, [*OVERRIDES, "env.val_opponent.simulations=10"], id="masac"),
    pytest.param(
        ConfigId.EXPERT_ITERATION_CONNECT_FOUR,
        [
            *OVERRIDES,
            "model.cfg.val_opponents=[{agent: random, every_n_epochs: 1}]",
            "model.cfg.dataset_simulations=2",
            "model.cfg.self_play_games=1",
            "model.cfg.self_play_simulations=2",
            "model.cfg.val_self_play_games=1",
        ],
        id="expert_iteration",
    ),
]


def fit(model: LitRLModule[Any], tmp_path: Path, max_epochs: int, ckpt_path: str | None = None) -> str:
    """Train up to `max_epochs`, from the checkpoint if there is one, and return the path of the best checkpoint."""
    callback = HuggingfaceCallback(
        mode=CheckpointMode.MAX, monitor=Metric.VAL_REWARD, upload_model=False, local_path=tmp_path
    )
    trainer = Trainer(
        callbacks=[callback],
        logger=LitRLLogger(save_dir=str(tmp_path.joinpath("mlruns"))),
        accelerator="cpu",
        max_epochs=max_epochs,
        limit_train_batches=STEPS_PER_EPOCH,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
    )
    trainer.fit(model, ckpt_path=ckpt_path, weights_only=False)
    return callback.best_model_path


@pytest.mark.parametrize(("config_id", "overrides"), RUNS)
def test_epoch_has_the_configured_steps_with_a_shorter_warm_start(
    config_id: ConfigId,
    overrides: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    cfg = get_config(config_id, overrides=overrides)
    uninterrupted = make_model(cfg)
    fit(uninterrupted, tmp_path.joinpath("uninterrupted"), max_epochs=2)

    first = make_model(cfg)
    checkpoint = fit(first, tmp_path.joinpath("first"), max_epochs=1)
    resumed = make_model(cfg)
    fit(resumed, tmp_path.joinpath("resumed"), max_epochs=2, ckpt_path=checkpoint)

    assert uninterrupted.trainer.num_training_batches == STEPS_PER_EPOCH
    assert resumed.trainer.num_training_batches == STEPS_PER_EPOCH
    assert resumed.trainer.global_step == uninterrupted.trainer.global_step

import os
from pathlib import Path
from typing import Any

import pytest
import torch
from lightning import Trainer

from litrl.common.config import ConfigId, get_config
from litrl.common.huggingface import HuggingfaceCallback
from litrl.common.logger import LitRLLogger
from litrl.model.base_module import LitRLModule
from litrl.model.make import make_model
from litrl.model.phase_timer import SECONDS_PREFIX
from litrl.schema.callback import CheckpointMode, Metric

STEPS_PER_EPOCH = 20
SAC_OVERRIDES = [
    "model.cfg.warm_start_steps=50",
    "model.cfg.buffer.batch_size=16",
    "model.cfg.buffer.max_size=1000",
    "model.cfg.val_episodes=2",
]
RUNS = [
    pytest.param(ConfigId.SAC_CARTPOLE, SAC_OVERRIDES, id="sac"),
    pytest.param(ConfigId.SAC_LUNAR_LANDER, SAC_OVERRIDES, id="sac_lunar_lander"),
    pytest.param(ConfigId.SAC_BREAKOUT, SAC_OVERRIDES, id="sac_breakout"),
    pytest.param(ConfigId.MASAC_CONNECT_FOUR, [*SAC_OVERRIDES, "env.val_opponent.simulations=10"], id="masac"),
    pytest.param(
        ConfigId.EXPERT_ITERATION_CONNECT_FOUR,
        [
            "model.cfg.warm_start_steps=20",
            "model.cfg.dataset_simulations=5",
            "model.cfg.self_play_games=2",  # an epoch's games fit in the buffer
            "model.cfg.self_play_simulations=5",
            "model.cfg.val_self_play_games=2",
            "model.cfg.buffer.batch_size=4",
            "model.cfg.buffer.max_size=100",
            "model.cfg.val_episodes=2",
            "model.cfg.val_opponents=[{agent: mcts, simulations: 10, exploration: 1.0, every_n_epochs: 1}, "
            "{agent: random, every_n_epochs: 1}]",
        ],
        id="expert_iteration",
    ),
]
ACCELERATORS = [
    "cpu",
    pytest.param(
        "auto",
        # GitHub's runners have no usable accelerator (MPS on the macOS runners runs out of memory).
        marks=pytest.mark.skipif(
            not (torch.cuda.is_available() or torch.backends.mps.is_available()) or "CI" in os.environ,
            reason="needs a GPU",
        ),
        id="gpu",
    ),
]


def fit(
    model: LitRLModule[Any], tmp_path: Path, max_epochs: int, accelerator: str, ckpt_path: str | None = None
) -> str:
    """Train up to `max_epochs`, from the checkpoint if there is one, and return the path of the best checkpoint."""
    callback = HuggingfaceCallback(
        mode=CheckpointMode.MAX, monitor=Metric.VAL_REWARD, upload_model=False, local_path=tmp_path
    )
    trainer = Trainer(
        callbacks=[callback],
        logger=LitRLLogger(save_dir=str(tmp_path.joinpath("mlruns"))),
        accelerator=accelerator,
        max_epochs=max_epochs,
        limit_train_batches=STEPS_PER_EPOCH,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
    )
    trainer.fit(model, ckpt_path=ckpt_path, weights_only=False)
    return callback.best_model_path


@pytest.mark.parametrize("accelerator", ACCELERATORS)
@pytest.mark.parametrize(("config_id", "overrides"), RUNS)
def test_resumed_run_ends_with_the_weights_of_an_uninterrupted_run(
    config_id: ConfigId,
    overrides: list[str],
    accelerator: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    cfg = get_config(config_id, overrides=overrides)
    uninterrupted = make_model(cfg)
    fit(uninterrupted, tmp_path.joinpath("uninterrupted"), max_epochs=2, accelerator=accelerator)

    first = make_model(cfg)
    checkpoint = fit(first, tmp_path.joinpath("first"), max_epochs=1, accelerator=accelerator)
    resumed = make_model(cfg)
    fit(resumed, tmp_path.joinpath("resumed"), max_epochs=2, accelerator=accelerator, ckpt_path=checkpoint)

    weights = uninterrupted.state_dict()
    assert resumed.state_dict().keys() == weights.keys()
    for name, value in resumed.state_dict().items():
        assert torch.equal(value, weights[name]), name
    # A trainer holds what it logged itself: the resumed one has an episode reward once an episode ends.
    metrics = {
        name: value for name, value in resumed.trainer.callback_metrics.items() if not name.startswith(SECONDS_PREFIX)
    }
    assert Metric.VAL_REWARD.value in metrics
    assert metrics == {name: uninterrupted.trainer.callback_metrics[name] for name in metrics}
    experience = uninterrupted.buffer[: len(uninterrupted.buffer)]
    resumed_experience = resumed.buffer[: len(resumed.buffer)]
    assert resumed_experience.keys() == experience.keys()
    for key in experience.keys():  # noqa: SIM118  # a tensordict iterates over its batch, not its keys
        assert torch.equal(resumed_experience[key], experience[key]), key


@pytest.mark.parametrize(("config_id", "overrides"), RUNS)
def test_resumed_run_continues_its_random_streams(
    config_id: ConfigId,
    overrides: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    cfg = get_config(config_id, overrides=overrides)
    first = make_model(cfg)
    checkpoint_path = fit(first, tmp_path, max_epochs=1, accelerator="cpu")
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    # Nothing draws between the checkpoint of the last epoch and the end of the run.
    expected_draws = [generator.random() for generator in first._generators()]
    expected_torch_draw = torch.rand(4)

    resumed = make_model(cfg)
    # Loading asks the trainer for the checkpoint's path, to find the replay buffer's entries next to it.
    resumed.trainer = Trainer(logger=False, enable_checkpointing=False, accelerator="cpu")
    resumed.trainer.ckpt_path = checkpoint_path
    resumed.on_load_checkpoint(checkpoint)

    assert [generator.random() for generator in resumed._generators()] == expected_draws
    assert torch.equal(torch.rand(4), expected_torch_draw)

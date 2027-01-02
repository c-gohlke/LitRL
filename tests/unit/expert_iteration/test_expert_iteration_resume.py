from pathlib import Path

import pytest
import torch
from lightning import Trainer

from litrl.common.config import ConfigId, get_config
from litrl.common.huggingface import HuggingfaceCallback
from litrl.common.logger import LitRLLogger
from litrl.model.expert_iteration import model as expert_iteration_model
from litrl.model.expert_iteration.model import ExpertIteration
from litrl.model.make import make_model
from litrl.schema.callback import CheckpointMode, Metric

OVERRIDES = [
    "model.cfg.warm_start_steps=20",
    "model.cfg.dataset_simulations=2",
    "model.cfg.self_play_games=1",
    "model.cfg.self_play_simulations=2",
    "model.cfg.val_self_play_games=1",
    "model.cfg.buffer.batch_size=4",
    "model.cfg.val_episodes=1",
    "model.cfg.val_opponents=[{agent: random, every_n_epochs: 1}]",
]


def fit(model: ExpertIteration, tmp_path: Path, max_epochs: int, ckpt_path: str | None = None) -> str:
    """Train up to `max_epochs`, from the checkpoint if there is one, and return the path of the best checkpoint."""
    callback = HuggingfaceCallback(
        mode=CheckpointMode.MAX, monitor=Metric.VAL_REWARD, upload_model=False, local_path=tmp_path
    )
    trainer = Trainer(
        callbacks=[callback],
        logger=LitRLLogger(save_dir=str(tmp_path.joinpath("mlruns"))),
        accelerator="cpu",
        max_epochs=max_epochs,
        limit_train_batches=2,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
    )
    trainer.fit(model, ckpt_path=ckpt_path, weights_only=False)
    return callback.best_model_path


def test_resumed_expert_iteration_run_keeps_its_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    cfg = get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=OVERRIDES)
    first = make_model(cfg)
    assert isinstance(first, ExpertIteration)
    checkpoint = fit(first, tmp_path.joinpath("first"), max_epochs=1)

    monkeypatch.setattr(expert_iteration_model, "gen_dataset", lambda **_: pytest.fail("generated a second dataset"))
    resumed = make_model(cfg)
    assert isinstance(resumed, ExpertIteration)
    fit(resumed, tmp_path.joinpath("resumed"), max_epochs=2, ckpt_path=checkpoint)

    kept = len(first.buffer)  # the resumed run adds the self-play games of its own epoch after them
    assert torch.equal(resumed.buffer[:kept]["visits"], first.buffer[:kept]["visits"])


def test_only_an_epoch_that_plays_every_opponent_saves_a_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    overrides = [
        *OVERRIDES,
        "model.cfg.self_play_games=0",
        "model.cfg.val_opponents=[{agent: random, every_n_epochs: 1}, "
        "{agent: mcts, simulations: 3, exploration: 1.0, every_n_epochs: 2}]",
    ]
    cfg = get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=overrides)
    first, second, resumed = (make_model(cfg) for _ in range(3))
    assert isinstance(first, ExpertIteration)
    assert isinstance(second, ExpertIteration)
    assert isinstance(resumed, ExpertIteration)

    assert fit(first, tmp_path.joinpath("one_epoch"), max_epochs=1) == ""
    checkpoint = fit(second, tmp_path.joinpath("three_epochs"), max_epochs=3)
    assert "epoch=1" in Path(checkpoint).name
    assert fit(resumed, tmp_path.joinpath("resumed"), max_epochs=3, ckpt_path=checkpoint) == checkpoint

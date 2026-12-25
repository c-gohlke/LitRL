from pathlib import Path

import pytest
from lightning import Trainer

from litrl.common.config import get_config
from litrl.common.logger import LitRLLogger
from litrl.model.make import make_model

MAX_EPOCHS = 2


def test_validation_videos_are_logged_to_the_run(tmp_path: Path) -> None:
    model = make_model(get_config("cartpole", "sac", overrides=["model.cfg.warm_start_steps=10"]).model)
    mlflow_logger = LitRLLogger(save_dir=tmp_path.joinpath("mlruns").as_uri())
    trainer = Trainer(
        max_epochs=MAX_EPOCHS,
        limit_train_batches=2,
        num_sanity_val_steps=1,
        logger=mlflow_logger,
        enable_checkpointing=False,
        enable_progress_bar=False,
        accelerator="cpu",
    )
    trainer.fit(model)

    videos = mlflow_logger.experiment.list_artifacts(mlflow_logger.run_id, "videos")
    assert sorted(Path(video.path).name for video in videos) == [
        f"rl_video-epoch-{epoch}.mp4" for epoch in range(MAX_EPOCHS)
    ]
    assert all(video.file_size > 0 for video in videos)


def test_alphago_validation_videos_are_logged_to_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)  # generate a tiny dataset, download nothing
    overrides = ["model.cfg.warm_start_steps=4", "model.cfg.buffer.batch_size=4"]
    model = make_model(get_config("connect_four", "alphago", overrides=overrides).model)
    mlflow_logger = LitRLLogger(save_dir=tmp_path.joinpath("mlruns").as_uri())
    trainer = Trainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        logger=mlflow_logger,
        enable_checkpointing=False,
        enable_progress_bar=False,
        accelerator="cpu",
    )
    trainer.fit(model)

    videos = mlflow_logger.experiment.list_artifacts(mlflow_logger.run_id, "videos")
    # One video per agent (actor, critic) and opponent (mcts_10, random), and nothing else.
    assert sorted(Path(video.path).name for video in videos) == [
        "actor_mcts_10-epoch-0.mp4",
        "actor_random-epoch-0.mp4",
        "critic_mcts_10-epoch-0.mp4",
        "critic_random-epoch-0.mp4",
    ]
    assert all(video.file_size > 0 for video in videos)

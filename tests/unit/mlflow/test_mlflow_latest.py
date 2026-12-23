from pathlib import Path
from typing import Generator

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from litrl.common.mlflow import get_latest_path, get_load_path

TAGS = {"model": "litrl.model.sac.model.Sac", "env": "CartPole-v1"}
TRAINED_EPOCHS = 20


@pytest.fixture()
def tracking_dir(tmp_path: Path) -> Generator[Path, None, None]:
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tmp_path.as_uri())
    yield tmp_path
    mlflow.set_tracking_uri(previous_uri)


def finished_run(tracking_dir: Path, end_time: int, tags: dict[str, str] | None = None, epochs: int = 20) -> Path:
    """Record a finished run with a checkpoint and return the checkpoint path."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name("test")
    experiment_id = experiment.experiment_id if experiment is not None else client.create_experiment("test")
    run = client.create_run(experiment_id, tags=TAGS if tags is None else tags)
    run_id = run.info.run_id
    client.set_tag(run_id, "run_id", run_id)
    client.log_metric(run_id, "epoch", epochs)
    client.set_terminated(run_id, end_time=end_time)
    checkpoint = tracking_dir.joinpath(experiment_id, run_id, "checkpoints", "model.ckpt")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    return checkpoint


def new_run_tags() -> dict[str, str]:
    """Tags as the default config builds them: they include the id of the run that is about to start."""
    return {**TAGS, "run_id": "0123456789abcdef0123456789abcdef"}


def test_latest_finds_an_earlier_run(tracking_dir: Path) -> None:
    checkpoint = finished_run(tracking_dir, end_time=1000)
    assert get_latest_path(new_run_tags()) == checkpoint
    assert get_load_path(new_run_tags(), "latest") == checkpoint


def test_latest_is_the_run_that_ended_last(tracking_dir: Path) -> None:
    ended_last = finished_run(tracking_dir, end_time=3000)
    finished_run(tracking_dir, end_time=1000)
    finished_run(tracking_dir, end_time=2000)
    assert get_latest_path(new_run_tags()) == ended_last


def test_latest_ignores_other_models_and_short_runs(tracking_dir: Path) -> None:
    finished_run(tracking_dir, end_time=1000, tags={**TAGS, "model": "litrl.model.alphago.model.AlphaGo"})
    finished_run(tracking_dir, end_time=2000, epochs=3)
    assert get_latest_path(new_run_tags()) is None

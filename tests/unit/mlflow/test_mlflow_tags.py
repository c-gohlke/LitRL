from pathlib import Path
from typing import Generator

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from litrl.common.logger import LitRLLogger

TAGS = {"model": "litrl.model.sac.model.Sac", "env": "CartPole-v1"}


@pytest.fixture()
def tracking_uri(tmp_path: Path) -> Generator[str, None, None]:
    previous_uri = mlflow.get_tracking_uri()
    uri = tmp_path.as_uri()
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(previous_uri)


def test_existing_run_gets_the_configured_tags(tracking_uri: str) -> None:
    """The run is created when the config is resolved, before the logger exists."""
    client = MlflowClient()
    run_id = client.create_run(client.create_experiment("test")).info.run_id
    assert "env" not in client.get_run(run_id).data.tags

    LitRLLogger(run_id=run_id, tags={**TAGS, "run_id": run_id}, save_dir=tracking_uri)

    tags = client.get_run(run_id).data.tags
    assert {key: tags[key] for key in TAGS} == TAGS
    assert tags["run_id"] == run_id
    found = mlflow.search_runs(search_all_experiments=True, filter_string="tags.env = 'CartPole-v1'")
    assert list(found["run_id"]) == [run_id]

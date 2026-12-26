from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from litrl.common.hub_upload import RunUploader, TrainingRun
from litrl.common.load import load_env_config
from tests.fixtures.lightning.boring import BoringValRewardLoggingActor

ENV_RESULTS = "models/CartPole-v1/results.yaml"
MODEL_RESULTS = "models/CartPole-v1/SomeModel/results.yaml"


@pytest.fixture()
def published(tmp_path: Path) -> dict[str, Path]:
    """Results files as the Hub client downloads them into its cache."""
    files = {ENV_RESULTS: tmp_path / "cache" / "env.yaml", MODEL_RESULTS: tmp_path / "cache" / "model.yaml"}
    files[ENV_RESULTS].parent.mkdir()
    files[ENV_RESULTS].write_text(yaml.dump({"SomeModel": 5.0, "OtherModel": 7.0}))
    files[MODEL_RESULTS].write_text(yaml.dump({"older-run": 5.0}))
    return files


@pytest.fixture()
def uploader(tmp_path: Path, published: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> RunUploader:
    monkeypatch.setenv("HF_MODEL_REPO", "someone/models")
    run = TrainingRun(
        cfg=BoringValRewardLoggingActor.default_config,
        env_cfg=BoringValRewardLoggingActor.default_env_config,
        run_id="some-run",
        model_identifier="SomeModel",
        log_dir=tmp_path / "mlruns",
        tempdir=tmp_path,
        mp4_dir=None,
        buffer=None,
    )
    run_uploader = RunUploader(run, upload_model=True, upload_dataset=False)

    def download(filename: str, **_: Any) -> str:
        return str(published[filename])

    api = MagicMock()
    api.list_repo_files.return_value = list(published)
    api.hf_hub_download.side_effect = download
    run_uploader.hf_api = api
    return run_uploader


def committed(run_uploader: RunUploader) -> dict[str, Any]:
    (operation,) = run_uploader.model_operations
    with Path(str(operation.path_or_fileobj)).open() as file:
        return {"path": operation.path_in_repo, "results": yaml.safe_load(file)}


def test_better_score_replaces_the_models_best_and_keeps_other_models(uploader: RunUploader) -> None:
    uploader.add_env_results(6.0)
    assert committed(uploader) == {"path": ENV_RESULTS, "results": {"SomeModel": 6.0, "OtherModel": 7.0}}


def test_worse_score_leaves_the_env_results_alone(uploader: RunUploader) -> None:
    uploader.add_env_results(4.0)
    assert not uploader.model_operations


def test_run_score_is_added_to_the_models_runs(uploader: RunUploader) -> None:
    uploader.add_model_results(6.0)
    assert committed(uploader) == {"path": MODEL_RESULTS, "results": {"older-run": 5.0, "some-run": 6.0}}


def test_new_run_is_listed_after_the_published_ones(uploader: RunUploader, published: dict[str, Path]) -> None:
    published[MODEL_RESULTS].write_text("z-run: 5.0\na-run: 5.0\n")
    uploader.add_model_results(5.0)
    assert list(committed(uploader)["results"]) == ["z-run", "a-run", "some-run"]


def test_downloaded_results_are_not_modified(uploader: RunUploader, published: dict[str, Path]) -> None:
    before = {name: path.read_text() for name, path in published.items()}
    uploader.add_env_results(6.0)
    uploader.add_model_results(6.0)
    assert {name: path.read_text() for name, path in published.items()} == before


def test_env_config_reads_back_from_its_upload(uploader: RunUploader) -> None:
    uploader.add_env_config()
    (operation,) = uploader.model_operations
    assert operation.path_in_repo == "models/CartPole-v1/SomeModel/some-run/env_config.yaml"
    assert load_env_config(Path(str(operation.path_or_fileobj))) == uploader.run.env_cfg

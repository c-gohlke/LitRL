from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest
from huggingface_hub.errors import RepositoryNotFoundError

from litrl.common.hub_upload import DATASET_REPO_TYPE, MODEL_REPO_TYPE, RunUploader, TrainingRun
from litrl.common.huggingface import HuggingfaceCallback
from tests.fixtures.lightning.boring import BoringValRewardLoggingActor

MODEL_REPO = "someone/models"
DATASET_REPO = "someone/datasets"


@pytest.fixture()
def callback(monkeypatch: pytest.MonkeyPatch) -> HuggingfaceCallback:
    monkeypatch.setenv("HF_MODEL_REPO", MODEL_REPO)
    monkeypatch.setenv("HF_DATASET_REPO", DATASET_REPO)
    return HuggingfaceCallback()


def uploader(*, upload: bool = True) -> RunUploader:
    """Build an uploader whose Hugging Face client is a mock, so that nothing reaches the network."""
    run = TrainingRun(
        cfg=BoringValRewardLoggingActor.default_config,
        env_cfg=BoringValRewardLoggingActor.default_env_config,
        run_id="some-run",
        model_identifier="SomeModel",
        log_dir=Path("mlruns"),
        tempdir=Path("temp"),
        mp4_dir=None,
        model=None,
        dummy_input=None,
        buffer=None,
    )
    run_uploader = RunUploader(run, upload_model=upload, upload_dataset=upload)
    run_uploader.hf_api = MagicMock()
    return run_uploader


def test_uploads_are_on_when_repos_are_configured(callback: HuggingfaceCallback) -> None:
    assert callback.upload_model
    assert callback.upload_dataset


@pytest.mark.parametrize("value", [None, ""])
def test_uploads_are_off_without_repos(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    for env_var in ("HF_MODEL_REPO", "HF_DATASET_REPO"):
        if value is None:
            monkeypatch.delenv(env_var, raising=False)
        else:
            monkeypatch.setenv(env_var, value)
    callback = HuggingfaceCallback()
    assert not callback.upload_model
    assert not callback.upload_dataset


def test_nothing_is_uploaded_when_uploads_are_off() -> None:
    run_uploader = uploader(upload=False)
    run_uploader.upload(best_model_path="model.ckpt", best_model_score=1.0)
    assert not run_uploader.hf_api.method_calls  # type: ignore[attr-defined]


def test_missing_repo_is_created() -> None:
    run_uploader = uploader()
    api = cast(MagicMock, run_uploader.hf_api)
    api.repo_info.side_effect = RepositoryNotFoundError("not found", response=MagicMock())
    run_uploader.ensure_repo(MODEL_REPO, MODEL_REPO_TYPE)
    api.create_repo.assert_called_once_with(MODEL_REPO, repo_type=MODEL_REPO_TYPE)


def test_existing_repo_is_not_created() -> None:
    run_uploader = uploader()
    run_uploader.ensure_repo(DATASET_REPO, DATASET_REPO_TYPE)
    cast(MagicMock, run_uploader.hf_api).create_repo.assert_not_called()


@pytest.mark.usefixtures("callback")
def test_model_repo_exists_before_results_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    run_uploader = uploader()

    def ensure_repo(repo_id: str, repo_type: str) -> None:
        del repo_type
        calls.append(f"ensure {repo_id}")

    monkeypatch.setattr(run_uploader, "ensure_repo", ensure_repo)
    for step in (
        "add_env_results",
        "add_model_results",
        "add_onnx_model",
        "add_checkpoint",
        "add_readme",
        "add_config",
        "add_env_config",
        "add_videos",
        "add_logs",
        "add_dataset",
    ):
        monkeypatch.setattr(run_uploader, step, lambda *_, step=step: calls.append(step))
    run_uploader.upload(best_model_path="model.ckpt", best_model_score=1.0)
    assert calls[:2] == [f"ensure {MODEL_REPO}", "add_env_results"]
    assert calls[-2:] == [f"ensure {DATASET_REPO}", "add_dataset"]
    assert cast(MagicMock, run_uploader.hf_api).create_commit.call_count == 2

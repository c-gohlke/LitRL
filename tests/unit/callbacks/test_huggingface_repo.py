from unittest.mock import MagicMock

import pytest
from huggingface_hub.errors import RepositoryNotFoundError

from litrl.common.huggingface import DATASET_REPO_TYPE, MODEL_REPO_TYPE, HuggingfaceCallback

MODEL_REPO = "someone/models"
DATASET_REPO = "someone/datasets"


@pytest.fixture()
def callback(monkeypatch: pytest.MonkeyPatch) -> HuggingfaceCallback:
    monkeypatch.setenv("HF_MODEL_REPO", MODEL_REPO)
    monkeypatch.setenv("HF_DATASET_REPO", DATASET_REPO)
    return HuggingfaceCallback()


def mock_api(callback: HuggingfaceCallback) -> MagicMock:
    """Replace the callback's Hugging Face client, so that nothing reaches the network."""
    api = MagicMock()
    callback.hf_api = api
    return api


def test_uploads_are_on_when_repos_are_configured(callback: HuggingfaceCallback) -> None:
    assert callback.upload_model
    assert callback.upload_dataset


@pytest.mark.parametrize("value", [None, ""])
def test_uploads_are_skipped_without_repos(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    for env_var in ("HF_MODEL_REPO", "HF_DATASET_REPO"):
        if value is None:
            monkeypatch.delenv(env_var, raising=False)
        else:
            monkeypatch.setenv(env_var, value)
    callback = HuggingfaceCallback()
    assert not callback.upload_model
    assert not callback.upload_dataset
    api = mock_api(callback)
    callback._upload_run()
    assert not api.method_calls


def test_missing_repo_is_created(callback: HuggingfaceCallback) -> None:
    api = mock_api(callback)
    api.repo_info.side_effect = RepositoryNotFoundError("not found", response=MagicMock())
    callback._ensure_repo(MODEL_REPO, MODEL_REPO_TYPE)
    api.create_repo.assert_called_once_with(MODEL_REPO, repo_type=MODEL_REPO_TYPE)


def test_existing_repo_is_not_created(callback: HuggingfaceCallback) -> None:
    api = mock_api(callback)
    callback._ensure_repo(DATASET_REPO, DATASET_REPO_TYPE)
    api.create_repo.assert_not_called()


def test_model_repo_exists_before_results_are_read(
    callback: HuggingfaceCallback,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    api = mock_api(callback)

    def ensure_repo(repo_id: str, repo_type: str) -> None:
        del repo_type
        calls.append(f"ensure {repo_id}")

    monkeypatch.setattr(callback, "_ensure_repo", ensure_repo)
    for step in (
        "_update_env_results",
        "_update_model_results",
        "_update_onnx_model",
        "_update_model",
        "_update_readme",
        "_update_cfg",
        "_update_hydra",
        "_update_mp4",
        "_update_logs",
        "_update_dataset",
    ):
        monkeypatch.setattr(callback, step, lambda step=step: calls.append(step))
    callback._upload_run()
    assert calls[:2] == [f"ensure {MODEL_REPO}", "_update_env_results"]
    assert calls[-2:] == [f"ensure {DATASET_REPO}", "_update_dataset"]
    assert api.create_commit.call_count == 2

from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import yaml
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from litrl.model.typing import ModelId
from scripts.huggingface.delete_run import delete_run

REPO = "someone/models"
ENV_RESULTS = "models/CartPole-v1/results.yaml"
SAC_RESULTS = "models/CartPole-v1/Sac/results.yaml"


def repo(tmp_path: Path, files: dict[str, Any]) -> MagicMock:
    """Stand in for a model repository that holds `files`: results as dicts, anything else as a bare path."""
    api = MagicMock()

    def download(repo_id: str, repo_type: str, filename: str) -> str:
        del repo_id, repo_type
        local_path = tmp_path.joinpath(filename.replace("/", "_"))
        local_path.write_text(yaml.dump(files[filename], sort_keys=False))
        return str(local_path)

    api.hf_hub_download.side_effect = download
    api.list_repo_files.return_value = list(files)
    return api


def committed(api: MagicMock) -> tuple[dict[str, dict[str, float]], set[str]]:
    """Split the commit's operations into the files it writes and the paths it deletes."""
    operations = api.create_commit.call_args.kwargs["operations"]
    written = {
        operation.path_in_repo: yaml.safe_load(cast(bytes, operation.path_or_fileobj))
        for operation in operations
        if isinstance(operation, CommitOperationAdd)
    }
    deleted = {operation.path_in_repo for operation in operations if isinstance(operation, CommitOperationDelete)}
    return written, deleted


def test_deleting_the_best_run_promotes_the_next_one(tmp_path: Path) -> None:
    api = repo(
        tmp_path,
        {
            ENV_RESULTS: {"Sac": 500.0, "AlphaGo": 1.0},
            SAC_RESULTS: {"old": 500.0, "new": 472.2},
            "models/CartPole-v1/Sac/old/model.pt": None,
        },
    )
    delete_run(api, REPO, "CartPole-v1", ModelId.SAC, "old")
    written, deleted = committed(api)
    assert written == {SAC_RESULTS: {"new": 472.2}, ENV_RESULTS: {"Sac": 472.2, "AlphaGo": 1.0}}
    assert deleted == {"models/CartPole-v1/Sac/old/"}


def test_remaining_runs_keep_their_order(tmp_path: Path) -> None:
    api = repo(tmp_path, {ENV_RESULTS: {"Sac": 500.0}, SAC_RESULTS: {"z-run": 1.0, "old": 500.0, "a-run": 1.0}})
    delete_run(api, REPO, "CartPole-v1", ModelId.SAC, "old")
    written, _ = committed(api)
    assert list(written[SAC_RESULTS]) == ["z-run", "a-run"]


def test_deleting_the_last_run_removes_the_results_files(tmp_path: Path) -> None:
    api = repo(tmp_path, {ENV_RESULTS: {"Sac": 500.0}, SAC_RESULTS: {"old": 500.0}})
    delete_run(api, REPO, "CartPole-v1", ModelId.SAC, "old")
    written, deleted = committed(api)
    assert written == {}
    assert deleted == {SAC_RESULTS, ENV_RESULTS}  # the run was listed without a folder


def test_unknown_run_changes_nothing(tmp_path: Path) -> None:
    api = repo(tmp_path, {ENV_RESULTS: {"Sac": 500.0}, SAC_RESULTS: {"old": 500.0}})
    with pytest.raises(KeyError, match="missing"):
        delete_run(api, REPO, "CartPole-v1", ModelId.SAC, "missing")
    api.create_commit.assert_not_called()

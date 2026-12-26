from pathlib import Path
from unittest.mock import MagicMock

import pytest

from scripts.huggingface.deploy_backend import deploy_backend
from scripts.huggingface.deploy_frontend import deploy_server, deploy_static

ROOT = Path(__file__).parents[3]


@pytest.fixture(autouse=True)
def _repos(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ["HF_BACKEND_REPO", "HF_MODEL_REPO", "HF_FRONTEND_SERVER_REPO", "HF_FRONTEND_STATIC_REPO"]:
        monkeypatch.setenv(name, f"someone/{name}")


def test_backend_space_mirrors_the_backend_folder() -> None:
    api = MagicMock()
    deploy_backend(ROOT, api)
    upload = api.upload_folder.call_args.kwargs
    assert upload["repo_id"] == "someone/HF_BACKEND_REPO"
    assert upload["folder_path"] == ROOT.joinpath("demo", "backend")
    assert "path_in_repo" not in upload
    assert upload["delete_patterns"] == "*"
    api.create_commit.assert_not_called()


def test_frontend_server_space_deletes_only_under_dist() -> None:
    api = MagicMock()
    deploy_server(ROOT, api)
    upload = api.upload_folder.call_args.kwargs
    assert upload["repo_id"] == "someone/HF_FRONTEND_SERVER_REPO"
    assert upload["folder_path"] == ROOT.joinpath("demo", "frontend", "dist")
    assert upload["path_in_repo"] == "dist"
    assert upload["delete_patterns"] == "*"
    committed = {operation.path_in_repo for operation in api.create_commit.call_args.kwargs["operations"]}
    assert committed == {"Dockerfile", "package.json", "package-lock.json", "vite.config.ts"}


def test_frontend_static_space_deletes_only_under_assets() -> None:
    api = MagicMock()
    deploy_static(ROOT, api)
    upload = api.upload_folder.call_args.kwargs
    assert upload["repo_id"] == "someone/HF_FRONTEND_STATIC_REPO"
    assert upload["folder_path"] == ROOT.joinpath("demo", "frontend", "dist")
    assert upload["path_in_repo"] == "."
    assert upload["delete_patterns"] == "assets/*"

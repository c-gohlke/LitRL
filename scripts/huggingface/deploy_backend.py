from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

SPACE_REPO_TYPE = "space"
SPACE_REPO_SDK = "docker"


def deploy_backend(root: Path, api: HfApi) -> None:
    try:
        files = api.list_repo_files(os.environ["HF_BACKEND_REPO"], repo_type=SPACE_REPO_TYPE)
        del files
    except RepositoryNotFoundError:
        api.create_repo(
            os.environ["HF_BACKEND_REPO"],
            repo_type=SPACE_REPO_TYPE,
            space_sdk=SPACE_REPO_SDK,
            space_secrets=[{"key": "HUGGINGFACE_TOKEN", "value": os.environ["HUGGINGFACE_TOKEN"]}],
        )

    # The Space mirrors demo/backend: files that are no longer there are deleted from it.
    api.upload_folder(
        repo_id=os.environ["HF_BACKEND_REPO"],
        repo_type=SPACE_REPO_TYPE,
        folder_path=root.joinpath("demo", "backend"),
        ignore_patterns=["**cache**", "*.egg-info"],
        delete_patterns="*",
        commit_message="Update Space",
    )

    # The backend reads the models it serves from this repository.
    api.add_space_variable(os.environ["HF_BACKEND_REPO"], "HF_MODEL_REPO", os.environ["HF_MODEL_REPO"])

    # The image installs litrl from PyPI, so it can change or fail to build while these files stay the same.
    # Unchanged files make no commit, and without a commit the Space would never build again.
    api.restart_space(os.environ["HF_BACKEND_REPO"], factory_reboot=True)


if __name__ == "__main__":
    import pyrootutils

    root = pyrootutils.setup_root(search_from=__file__)
    api = HfApi(token=os.environ.get("HUGGINGFACE_TOKEN"))
    deploy_backend(root, api)

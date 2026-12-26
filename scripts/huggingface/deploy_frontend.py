from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

SPACE_REPO_TYPE = "space"


def deploy_static(root: Path, api: HfApi) -> None:
    hf_readme_path = "README.md"
    local_readme_path = root.joinpath("demo", "frontend", "README.md")
    api.create_commit(
        repo_id=os.environ["HF_FRONTEND_STATIC_REPO"],
        repo_type=SPACE_REPO_TYPE,
        operations=[
            CommitOperationAdd(
                path_in_repo=hf_readme_path,
                path_or_fileobj=local_readme_path,
            ),
        ],
        commit_message="Update Space",
    )

    api.upload_folder(
        repo_id=os.environ["HF_FRONTEND_STATIC_REPO"],
        repo_type=SPACE_REPO_TYPE,
        path_in_repo=".",
        folder_path=root.joinpath("demo", "frontend", "dist"),
        # Vite names the bundles after their content, so every build leaves the previous ones behind.
        delete_patterns="assets/*",
    )


def deploy_server(root: Path, api: HfApi) -> None:
    # # TODO tmpfile README.md
    operations: list[CommitOperationAdd] = [
        CommitOperationAdd(
            path_in_repo=file,
            path_or_fileobj=root.joinpath("demo", "frontend", file),
        )
        for file in ["Dockerfile", "package.json", "package-lock.json", "vite.config.ts"]
    ]
    api.create_commit(
        repo_id=os.environ["HF_FRONTEND_SERVER_REPO"],
        repo_type=SPACE_REPO_TYPE,
        operations=operations,
        commit_message="Update Space",
    )
    api.upload_folder(
        repo_id=os.environ["HF_FRONTEND_SERVER_REPO"],
        repo_type=SPACE_REPO_TYPE,
        path_in_repo="dist",
        folder_path=root.joinpath("demo", "frontend", "dist"),
        # Patterns are relative to dist/: the Space's files outside of it are kept.
        delete_patterns="*",
    )


if __name__ == "__main__":
    import pyrootutils

    root = pyrootutils.setup_root(__file__)
    api = HfApi(token=os.environ.get("HUGGINGFACE_TOKEN"))
    deploy_static(root, api)
    deploy_server(root, api)

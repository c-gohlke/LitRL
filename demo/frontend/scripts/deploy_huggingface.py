from huggingface_hub import HfApi, CommitOperationAdd, login  # type: ignore[import]
import os


def deploy_static(api: HfApi) -> None:
    STATIC_SPACE_REPO = "c-gohlke/litrl"
    STATIC_SPACE_REPO_TYPE = "space"

    hf_readme_path = "README.md"
    local_readme_path = "README.md"
    api.create_commit(
        repo_id=STATIC_SPACE_REPO,
        repo_type=STATIC_SPACE_REPO_TYPE,
        operations=[
            CommitOperationAdd(
                path_in_repo=hf_readme_path,
                path_or_fileobj=local_readme_path,
            )
        ],
        commit_message="Update Space",
    )

    api.upload_folder(
        repo_id=STATIC_SPACE_REPO,
        repo_type=STATIC_SPACE_REPO_TYPE,
        path_in_repo=".",
        folder_path="dist",
    )


def deploy_server(api: HfApi) -> None:
    SERVER_SPACE_REPO = "c-gohlke/litrl-demo"
    SERVER_SPACE_REPO_TYPE = "space"

    # # TODO tmpfile README.md
    operations: list[CommitOperationAdd] = []
    for file in ["Dockerfile", "package.json"]:
        operations.append(
            CommitOperationAdd(
                path_in_repo=file,
                path_or_fileobj=file,
            )
        )
    api.create_commit(
        repo_id=SERVER_SPACE_REPO,
        repo_type=SERVER_SPACE_REPO_TYPE,
        operations=operations,
        commit_message="Update Space",
    )
    api.upload_folder(
        repo_id=SERVER_SPACE_REPO,
        repo_type=SERVER_SPACE_REPO_TYPE,
        path_in_repo="dist",
        folder_path="dist",
    )


if __name__ == "__main__":
    import pyrootutils  # type: ignore[import]

    pyrootutils.setup_root(__file__, cwd=True)
    login(token=os.environ.get("HUGGINGFACE_TOKEN"))
    api = HfApi()
    os.system("npm run build")
    deploy_static(api)
    deploy_server(api)

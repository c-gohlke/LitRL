if __name__ == "__main__":  # noqa: INP001
    import os

    import pyrootutils
    from huggingface_hub import CommitOperationAdd, HfApi, login
    from huggingface_hub.utils._errors import RepositoryNotFoundError

    root = pyrootutils.setup_root(search_from=__file__)
    login(token=os.environ.get("HUGGINGFACE_TOKEN"))
    api = HfApi()

    SPACE_REPO = "c-gohlke/litrl-api"
    SPACE_REPO_TYPE = "space"
    SPACE_REPO_SDK = "docker"

    try:
        files = api.list_repo_files(SPACE_REPO, repo_type=SPACE_REPO_TYPE)
        del files
    except RepositoryNotFoundError:
        api.create_repo(
            SPACE_REPO,
            repo_type=SPACE_REPO_TYPE,
            space_sdk=SPACE_REPO_SDK,
            space_secrets=[{"HUGGINGFACE_TOKEN", os.environ.get("HUGGINGFACE_TOKEN")}],
        )

    operations = [
        CommitOperationAdd(
            path_in_repo=file,
            path_or_fileobj=root.joinpath("demo", "backend", file),
        )
        for file in ["Dockerfile", "README.md", "run.py"]
    ]
    api.create_commit(
        repo_id=SPACE_REPO,
        repo_type=SPACE_REPO_TYPE,
        operations=operations,
        commit_message="Update Space",
    )

    api.upload_folder(
        repo_id=SPACE_REPO,
        repo_type=SPACE_REPO_TYPE,
        path_in_repo="src",
        folder_path=root.joinpath("demo", "backend", "src"),
        ignore_patterns=["**cache**", "*.egg-info"],
    )

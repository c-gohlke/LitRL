if __name__ == "__main__":
    import os

    import pyrootutils
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    root = pyrootutils.setup_root(search_from=__file__)
    api = HfApi(token=os.environ.get("HUGGINGFACE_TOKEN"))

    SPACE_REPO_TYPE = "space"
    SPACE_REPO_SDK = "docker"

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

    operations = [
        CommitOperationAdd(
            path_in_repo=file,
            path_or_fileobj=root.joinpath("demo", "backend", file),
        )
        for file in ["Dockerfile", "README.md", "run.py"]
    ]
    api.create_commit(
        repo_id=os.environ["HF_BACKEND_REPO"],
        repo_type=SPACE_REPO_TYPE,
        operations=operations,
        commit_message="Update Space",
    )

    api.upload_folder(
        repo_id=os.environ["HF_BACKEND_REPO"],
        repo_type=SPACE_REPO_TYPE,
        path_in_repo="src",
        folder_path=root.joinpath("demo", "backend", "src"),
        ignore_patterns=["**cache**", "*.egg-info"],
    )

    # The backend reads the models it serves from this repository.
    api.add_space_variable(os.environ["HF_BACKEND_REPO"], "HF_MODEL_REPO", os.environ["HF_MODEL_REPO"])

    # The image installs litrl from PyPI, so it can change or fail to build while these files stay the same.
    # Unchanged files make no commit, and without a commit the Space would never build again.
    api.restart_space(os.environ["HF_BACKEND_REPO"], factory_reboot=True)

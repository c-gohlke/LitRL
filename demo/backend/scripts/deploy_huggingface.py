if __name__ == "__main__":
    from huggingface_hub import HfApi, CommitOperationAdd, login
    import os
    from huggingface_hub.utils._errors import RepositoryNotFoundError  # type: ignore[import]
    
    login(token=os.environ.get("HUGGINGFACE_TOKEN"))
    api = HfApi()

    SPACE_REPO = "c-gohlke/litrl-api"
    SPACE_REPO_TYPE = "space"
    SPACE_REPO_SDK =  "docker"


    try:
        files = api.list_repo_files(SPACE_REPO, repo_type=SPACE_REPO_TYPE)
        del files
    except RepositoryNotFoundError:
        api.create_repo(SPACE_REPO, repo_type=SPACE_REPO_TYPE, space_sdk=SPACE_REPO_SDK, space_secrets=[
            {
                "HUGGINGFACE_TOKEN", os.environ.get("HUGGINGFACE_TOKEN")
            }
        ]
        )

    operations = []
    hf_dockerfile_path = "Dockerfile"
    local_dockerfile_path = "Dockerfile"
    operations.append(
        CommitOperationAdd(
            path_in_repo=hf_dockerfile_path,
            path_or_fileobj=local_dockerfile_path,
        )
    )
    hf_makefile_path = "Makefile"
    local_makefile_path = "Makefile"
    operations.append(
        CommitOperationAdd(
            path_in_repo=hf_makefile_path,
            path_or_fileobj=local_makefile_path,
        )
    )    
    hf_pyproject_path = "pyproject.toml"
    local_pyproject_path = "pyproject.toml"
    operations.append(
        CommitOperationAdd(
            path_in_repo=hf_pyproject_path,
            path_or_fileobj=local_pyproject_path,
        )
    )
    hf_readme_path = "README.md"
    local_readme_path = "README.md"
    operations.append(
        CommitOperationAdd(
            path_in_repo=hf_readme_path,
            path_or_fileobj=local_readme_path,
        )
    )
    api.create_commit(
        repo_id=SPACE_REPO,
        repo_type=SPACE_REPO_TYPE,
        operations=operations,
        commit_message="Update Space",
    )
    
    api.upload_folder(repo_id=SPACE_REPO, repo_type=SPACE_REPO_TYPE, path_in_repo="src", folder_path="src", ignore_patterns=["**cache**", "*.egg-info"])

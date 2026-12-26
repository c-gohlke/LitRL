"""Remove a published run from the model repository, with its lines in the results files.

uv run python -m scripts.huggingface.delete_run --env CartPole-v1 --model Sac --run-id <run id>
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

from litrl.model.typing import ModelId

MODEL_REPO_TYPE = "model"


def read_results(api: HfApi, repo_id: str, path: str) -> dict[str, float]:
    local_path = api.hf_hub_download(repo_id=repo_id, repo_type=MODEL_REPO_TYPE, filename=path)
    with Path(local_path).open() as file:
        return yaml.safe_load(file)  # type: ignore[no-any-return]


def results_operation(path: str, results: dict[str, float]) -> CommitOperationAdd | CommitOperationDelete:
    """Write the results file, or delete it once it lists nothing."""
    if len(results) == 0:
        return CommitOperationDelete(path_in_repo=path)
    return CommitOperationAdd(path_in_repo=path, path_or_fileobj=yaml.dump(results, sort_keys=False).encode())


def delete_run(api: HfApi, repo_id: str, env: str, model: ModelId, run_id: str) -> None:
    """Delete the run's folder and make the results files rank the runs that remain, in one commit."""
    env_results_path = f"models/{env}/results.yaml"
    model_dir = f"models/{env}/{model.value}"
    model_results_path = f"{model_dir}/results.yaml"
    run_dir = f"{model_dir}/{run_id}"

    model_results = read_results(api, repo_id, model_results_path)
    del model_results[run_id]
    env_results = read_results(api, repo_id, env_results_path)
    if len(model_results) == 0:
        del env_results[model.value]
    else:
        env_results[model.value] = max(model_results.values())

    operations = [
        results_operation(model_results_path, model_results),
        results_operation(env_results_path, env_results),
    ]
    # A run can be listed in the results without a folder.
    if any(file.startswith(f"{run_dir}/") for file in api.list_repo_files(repo_id, repo_type=MODEL_REPO_TYPE)):
        operations.append(CommitOperationDelete(path_in_repo=f"{run_dir}/", is_folder=True))
    api.create_commit(
        repo_id=repo_id,
        repo_type=MODEL_REPO_TYPE,
        operations=operations,
        commit_message=f"Delete run {run_id} of {model.value} on {env}",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True, help="the env's folder in the model repository, e.g. CartPole-v1")
    parser.add_argument(
        "--model",
        required=True,
        type=ModelId,
        metavar="|".join(model.value for model in ModelId),
        help="the model's folder",
    )
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    delete_run(
        HfApi(token=os.environ.get("HUGGINGFACE_TOKEN")),
        os.environ["HF_MODEL_REPO"],
        args.env,
        args.model,
        args.run_id,
    )

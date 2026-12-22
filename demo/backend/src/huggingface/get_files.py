from __future__ import annotations

import os
from pathlib import Path

import yaml
from huggingface_hub import HfApi

from src.constants import MODEL_REPO_TYPE


def get_mp4_paths(environments: list[str]) -> dict[str, Path]:
    mp4_paths: dict[str, Path] = {}
    for env in environments:
        filename = "demo.mp4" if env != "ConnectFour-v3" else "critic_mcts_500|epoch|1.mp4"
        mp4_paths[env] = get_best(env, filename=filename)
    return mp4_paths


def get_best(env: str, filename: str = "demo.mp4") -> Path:
    hf_api = HfApi(token=os.environ.get("HUGGINGFACE_TOKEN"))  # the model repo is public; a token is optional
    hf_env_results_path = f"models/{env}/results.yaml"
    local_env_results_path = hf_api.hf_hub_download(
        repo_id=os.environ["HF_MODEL_REPO"],
        repo_type=MODEL_REPO_TYPE,
        filename=hf_env_results_path,
    )
    with Path(local_env_results_path).open() as f:
        env_results = yaml.safe_load(f)
    best_model_type = max(env_results, key=lambda model: env_results[model])
    model_results_path = f"models/{env}/{best_model_type}/results.yaml"
    local_model_results_path = hf_api.hf_hub_download(
        repo_id=os.environ["HF_MODEL_REPO"],
        repo_type=MODEL_REPO_TYPE,
        filename=model_results_path,
    )
    with Path(local_model_results_path).open() as f:
        model_results = yaml.safe_load(f)

    best_model = max(model_results, key=lambda model: model_results[model])
    hf_path = f"models/{env}/{best_model_type}/{best_model}/{filename}"

    files = hf_api.list_repo_files(
        os.environ["HF_MODEL_REPO"],
        repo_type=MODEL_REPO_TYPE,
    )
    if hf_path not in files:
        for file in files:
            if file.startswith(f"models/{env}/{best_model_type}/{best_model}") and Path(file).suffix == ".mp4":
                hf_path = file
                break
    return Path(
        hf_api.hf_hub_download(repo_id=os.environ["HF_MODEL_REPO"], repo_type=MODEL_REPO_TYPE, filename=hf_path),
    )

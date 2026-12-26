from __future__ import annotations

import os
from pathlib import Path

import yaml
from huggingface_hub import HfApi

from src.constants import MODEL_REPO_TYPE, RUN_VIDEO


def get_mp4_paths(environments: list[str]) -> dict[str, Path]:
    return {env: get_best(env) for env in environments}


def get_best(env: str) -> Path:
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
    return Path(
        hf_api.hf_hub_download(
            repo_id=os.environ["HF_MODEL_REPO"],
            repo_type=MODEL_REPO_TYPE,
            filename=f"models/{env}/{best_model_type}/{best_model}/{RUN_VIDEO}",
        ),
    )

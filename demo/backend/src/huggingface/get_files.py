from __future__ import annotations

import os
from pathlib import Path

import yaml
from huggingface_hub import HfApi

from src.constants import MODEL_REPO_TYPE

DEMO_VIDEO = "demo.mp4"


def get_mp4_paths(environments: list[str]) -> dict[str, Path]:
    return {env: get_best(env) for env in environments}


def pick_video(files: list[str], run_dir: str) -> str:
    """Pick the video of a run: `demo.mp4` if it has one, otherwise its first video by name.

    Older runs were uploaded with a `demo.mp4`; newer ones carry `<prefix>-epoch-<n>.mp4` validation videos.
    """
    videos = sorted(file for file in files if file.startswith(f"{run_dir}/") and Path(file).suffix == ".mp4")
    if len(videos) == 0:
        msg = f"No video found in {run_dir}"
        raise FileNotFoundError(msg)
    demo_video = f"{run_dir}/{DEMO_VIDEO}"
    return demo_video if demo_video in videos else videos[0]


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
    files = hf_api.list_repo_files(
        os.environ["HF_MODEL_REPO"],
        repo_type=MODEL_REPO_TYPE,
    )
    hf_path = pick_video(files, run_dir=f"models/{env}/{best_model_type}/{best_model}")
    return Path(
        hf_api.hf_hub_download(repo_id=os.environ["HF_MODEL_REPO"], repo_type=MODEL_REPO_TYPE, filename=hf_path),
    )

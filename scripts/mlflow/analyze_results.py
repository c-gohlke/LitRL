import os
import shutil
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download
from loguru import logger

from litrl.common.huggingface import MODEL_REPO_TYPE
from litrl.env.typing import EnvId
from litrl.model.typing import ModelId


def main(env_name: EnvId, model_name: ModelId, run_id: str) -> None:
    experiment_id = "0"
    mlruns_path = f"models/{env_name}/{model_name.value}/{run_id}/mlruns"
    local_path = Path("mlruns")
    experiment_path = local_path.joinpath(experiment_id)
    snapshot_path = Path(
        snapshot_download(
            repo_id=os.environ["HF_MODEL_REPO"],
            allow_patterns=f"{mlruns_path}*",
            repo_type=MODEL_REPO_TYPE,
        ),
    )
    local_run_path = experiment_path.joinpath(run_id)
    if not local_run_path.exists():
        shutil.copytree(
            src=str(snapshot_path.joinpath(mlruns_path)),
            dst=str(local_run_path),
        )
    else:
        msg = f"File {local_run_path} already there"
        logger.warning(msg)

    experiment_meta_path = experiment_path.joinpath("meta.yaml")
    if not experiment_meta_path.exists():
        experiment_metadata = {  # TODO less hardcoded
            "artifact_location": f"file//{experiment_path.absolute()}",
            "creation_time": 1707040606940,
            "experiment_id": experiment_id,
            "last_update_time": 1707040606940,
            "lifecycle_stage": "active",
            "name": "Default",
        }
        with experiment_meta_path.open("w") as f:
            yaml.dump(experiment_metadata, f, default_flow_style=False)
    os.system("mlflow ui")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="ConnectFour-v3")
    parser.add_argument("--model", type=ModelId, default=ModelId.ALPHAGO)
    parser.add_argument("--run-id", default="c41c930321fa46aaa184a10a086755d7")
    args = parser.parse_args()

    main(args.env, args.model, args.run_id)

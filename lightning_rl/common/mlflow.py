from omegaconf import DictConfig, OmegaConf
import mlflow
from pathlib import Path
from mlflow.entities import ViewType
from loguru import logger
import pandas as pd

def get_load_path(tags: dict[str, str])->Path|None:
    filter_string = ""
    for i, (key, value) in enumerate(tags.items()):
        if i > 0:
            filter_string += " AND "
        filter_string += f"tags.{key} = '{value}'"
    filter_string += " AND metrics.epoch > 10"
    logger.debug(filter_string)
    recent_run: pd.DataFrame = mlflow.search_runs(
        search_all_experiments=True,
        filter_string=filter_string,
        order_by=["metrics.end_time DESC"],
        max_results=1
    )
    checkpoint_dir = get_checkpoint_dir(recent_run)
    return get_load_path_from_dir(checkpoint_dir)

def get_checkpoint_dir(recent_run: pd.DataFrame)->Path|None:
    if len(recent_run) == 0:
        return None
    elif len(recent_run) > 1:
        raise ValueError("More than one model found")
    info = recent_run.loc[0]
    tracking_uri = mlflow.get_tracking_uri().replace("file://", "")
    model_path = Path(tracking_uri).joinpath(info["experiment_id"], info["run_id"], "checkpoints")
    return model_path

def get_load_path_from_dir(checkpoint_dir: Path)->Path|None:
    if not checkpoint_dir.exists():
        return None
    checkpoint_files = list(checkpoint_dir.glob("*.ckpt"))
    if len(checkpoint_files) == 0:
        return None
    elif len(checkpoint_files) > 1:
        logger.warning("More than one checkpoint found")
    return checkpoint_files[0]
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from huggingface_hub import HfApi
from pydantic import TypeAdapter

from litrl.common.huggingface import DEFAULT_MODEL_REPO
from litrl.model.alphago.model import AlphaGo
from litrl.model.sac.masac import MaSac
from litrl.model.sac.model import Sac
from litrl.model.typing import ModelId
from litrl.schema.env import EnvSchema
from litrl.schema.model import AnyModelConfigSchema, ModelConfigSchema

if TYPE_CHECKING:
    from litrl.env.typing import GymId, PettingZooId
    from litrl.model.base_module import LitRLModule

MODELS: dict[ModelId, type[LitRLModule[Any]]] = {ModelId.ALPHAGO: AlphaGo, ModelId.SAC: Sac, ModelId.MASAC: MaSac}


def load_model_config(path: Path) -> ModelConfigSchema[Any]:
    """Read a `model_config.yaml` written by the Hugging Face callback."""
    with path.open("r") as file:
        fields = yaml.safe_load(file)
    return TypeAdapter(AnyModelConfigSchema[Any]).validate_python(fields)


def load_env_config(path: Path) -> EnvSchema:
    """Read an `env_config.yaml` written by the Hugging Face callback."""
    with path.open("r") as file:
        return EnvSchema(**yaml.safe_load(file))


def _download(filename: str) -> Path:
    api = HfApi(token=os.environ.get("HUGGINGFACE_TOKEN"))  # the default model repo is public; a token is optional
    return Path(api.hf_hub_download(os.environ.get("HF_MODEL_REPO", DEFAULT_MODEL_REPO), filename=filename))


def best_run_id(env: PettingZooId | GymId, model: ModelId) -> str:
    """Name the published run of `model` on `env` with the best score; of equal scores, the newest run."""
    with _download(f"models/{env.value}/{model.value}/results.yaml").open() as file:
        results: dict[str, float] = yaml.safe_load(file)
    # The results list runs in upload order, and `max` keeps the first of equal scores.
    return max(reversed(results), key=lambda run_id: results[run_id])


def load(
    env: PettingZooId | GymId,
    model: ModelId,
    run_id: str,
) -> Any:
    """Build a published model from its configs and load its checkpoint."""
    run_dir = f"models/{env.value}/{model.value}/{run_id}"
    model_path = _download(f"{run_dir}/model.pt")
    cfg = load_model_config(_download(f"{run_dir}/model_config.yaml"))
    env_cfg = load_env_config(_download(f"{run_dir}/env_config.yaml"))
    # The checkpoint comes from our own model repo and holds the pickled config next to the weights.
    return MODELS[model].load_from_checkpoint(model_path, cfg=cfg, env_cfg=env_cfg, weights_only=False)  # nosec B614

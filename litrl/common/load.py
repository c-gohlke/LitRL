from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from huggingface_hub import HfApi
from pydantic import TypeAdapter

from litrl.common.huggingface import DEFAULT_MODEL_REPO
from litrl.model.alphago.model import AlphaGo
from litrl.schema.env import EnvSchema
from litrl.schema.model import AnyModelConfigSchema, ModelConfigSchema

if TYPE_CHECKING:
    from litrl.env.typing import PettingZooId
    from litrl.model.typing import ModelId


def load_model_config(path: Path) -> ModelConfigSchema[Any]:
    """Read a `model_config.yaml` written by the Hugging Face callback."""
    with path.open("r") as file:
        fields = yaml.safe_load(file)
    return TypeAdapter(AnyModelConfigSchema[Any]).validate_python(fields)


def load_env_config(path: Path) -> EnvSchema:
    """Read an `env_config.yaml` written by the Hugging Face callback."""
    with path.open("r") as file:
        return EnvSchema(**yaml.safe_load(file))


def load(
    env: PettingZooId,
    model: ModelId,
    run_id: str,
) -> Any:
    api = HfApi(token=os.environ.get("HUGGINGFACE_TOKEN"))  # the default model repo is public; a token is optional
    repo_id = os.environ.get("HF_MODEL_REPO", DEFAULT_MODEL_REPO)

    model_path = api.hf_hub_download(repo_id, filename=f"models/{env}/{model}/{run_id}/model.pt")
    config_path = api.hf_hub_download(
        repo_id,
        filename=f"models/{env}/{model}/{run_id}/model_config.yaml",
    )

    env_config_path = api.hf_hub_download(repo_id, filename=f"models/{env}/{model}/{run_id}/env_config.yaml")

    cfg = load_model_config(Path(config_path))
    env_cfg = load_env_config(Path(env_config_path))

    if model == "AlphaGo":
        # The checkpoint comes from our own model repo and holds the pickled config next to the weights.
        return AlphaGo.load_from_checkpoint(model_path, cfg=cfg, env_cfg=env_cfg, weights_only=False)  # nosec B614
    raise NotImplementedError(model)

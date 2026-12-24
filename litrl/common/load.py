from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import yaml
from huggingface_hub import HfApi

from litrl.common.huggingface import DEFAULT_MODEL_REPO
from litrl.model.alphago.model import AlphaGo
from litrl.schema.model import ModelConfigSchema, NetworkType

if TYPE_CHECKING:
    from litrl.env.typing import PettingZooId
    from litrl.model.typing import ModelId


LEGACY_TARGET_ENTROPY_SCALE = 0.89


def _upgrade_legacy_config(fields: dict[Any, Any]) -> dict[Any, Any]:
    """Fill in what the configs of runs published before the current schema lack."""
    fields = dict(fields)
    if "target_entropy" in fields:  # replaced by a required scale of the maximum entropy
        del fields["target_entropy"]
        fields.setdefault("target_entropy_scale", LEGACY_TARGET_ENTROPY_SCALE)
    fields.setdefault("network", NetworkType.MLP)  # the only network there was before it became a choice
    return fields


def _match_checkpoint_depth(cfg: ModelConfigSchema[Any], model_path: str) -> ModelConfigSchema[Any]:
    """Give the config the depth of the stored networks.

    The first AlphaGo runs were published while the networks ignored `n_hidden_layers`, so their config can
    name a depth their weights do not have.
    """
    # The checkpoint comes from our own model repo and holds the pickled config next to the weights.
    state_dict = torch.load(model_path, map_location="cpu", weights_only=False)["state_dict"]  # nosec B614
    n_linear_layers = sum(key.startswith("actor.net.") and key.endswith(".weight") for key in state_dict)
    return dataclasses.replace(cfg, n_hidden_layers=n_linear_layers - 2)  # all but the input and output layers


LEGACY_SCHEMA_TAGS = (
    "tag:yaml.org,2002:python/object:litrl.schema.model.BufferSchema",
    "tag:yaml.org,2002:python/object:litrl.schema.model.ModelConfigSchema",
    "tag:yaml.org,2002:python/object:litrl.schema.env.EnvSchema",
    "tag:yaml.org,2002:python/object:litrl.schema.agent.AgentSchema",
)
LEGACY_NETWORK_TAG = "tag:yaml.org,2002:python/object/apply:litrl.schema.model.NetworkType"


class _ModelConfigLoader(yaml.SafeLoader):
    """Read configs as plain data, including those published with Python object tags.

    Configs are written as plain YAML now. Older runs on the Hub tag each schema with its Python class; those
    tags are read here as the mappings they hold, and no Python object is built by the loader.
    """


def _construct_legacy_schema(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    return loader.construct_mapping(node, deep=True)


def _construct_legacy_network(loader: yaml.SafeLoader, node: yaml.SequenceNode) -> Any:
    return loader.construct_sequence(node)[0]


for _tag in LEGACY_SCHEMA_TAGS:
    _ModelConfigLoader.add_constructor(_tag, _construct_legacy_schema)
_ModelConfigLoader.add_constructor(LEGACY_NETWORK_TAG, _construct_legacy_network)


def load_model_config(path: Path) -> ModelConfigSchema[Any]:
    """Read a `model_config.yaml` written by the Hugging Face callback, in the current or the legacy format."""
    with path.open("r") as file:
        fields = yaml.load(file, _ModelConfigLoader)  # nosec B506  # a SafeLoader subclass
    fields = fields.get("root", fields)  # legacy files wrap the config in a `root` key
    return ModelConfigSchema(**_upgrade_legacy_config(fields))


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

    cfg = load_model_config(Path(config_path))

    if model == "AlphaGo":
        return AlphaGo.load_from_checkpoint(
            model_path,
            cfg=_match_checkpoint_depth(cfg, model_path),
            weights_only=False,
        )
    raise NotImplementedError(model)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="ConnectFour-v3")
    parser.add_argument("--model", default="AlphaGo")
    parser.add_argument("--run-id", default="c3c5b1d8-7c10-4aa8-94c1-64374acf1f21")
    args = parser.parse_args()
    load(args.env, args.model, args.run_id)

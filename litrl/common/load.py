from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from huggingface_hub import HfApi

from litrl.model.alphago.model import AlphaGo
from litrl.schema.agent import AgentSchema
from litrl.schema.env import EnvSchema
from litrl.schema.model import BufferSchema, ModelConfigSchema

if TYPE_CHECKING:
    from pydantic import BaseModel

    from litrl.env.typing import PettingZooId
    from litrl.model.typing import ModelId


def load(
    env: PettingZooId,
    model: ModelId,
    run_id: str,
) -> Any:
    api = HfApi(token=os.environ["HUGGINGFACE_TOKEN"])

    model_path = api.hf_hub_download(os.environ["HF_MODEL_REPO"], filename=f"models/{env}/{model}/{run_id}/model.pt")
    config_path = api.hf_hub_download(
        os.environ["HF_MODEL_REPO"],
        filename=f"models/{env}/{model}/{run_id}/model_config.yaml",
    )

    constructors = {
        "tag:yaml.org,2002:python/object:litrl.schema.model.BufferSchema": BufferSchema,
        "tag:yaml.org,2002:python/object:litrl.schema.model.ModelConfigSchema": ModelConfigSchema,
        "tag:yaml.org,2002:python/object:litrl.schema.env.EnvSchema": EnvSchema,
        "tag:yaml.org,2002:python/object:litrl.schema.agent.AgentSchema": AgentSchema,
    }

    def custom_schema_constructor(
        loader: yaml.FullLoader,
        node: yaml.MappingNode,
        pydantic_model: type[BaseModel],
    ) -> Any:
        return pydantic_model(**loader.construct_mapping(node, deep=True))  # type: ignore[arg-type]

    from functools import partial

    for key, value in constructors.items():
        yaml.add_constructor(key, partial(custom_schema_constructor, pydantic_model=value))

    with Path(config_path).open("r") as f:
        cfg = yaml.load(f, yaml.FullLoader)["root"]  # nosec

    if model == "AlphaGo":
        return AlphaGo.load_from_checkpoint(model_path, cfg=cfg)
    raise NotImplementedError(model)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="ConnectFour-v3")
    parser.add_argument("--model", default="AlphaGo")
    parser.add_argument("--run-id", default="c3c5b1d8-7c10-4aa8-94c1-64374acf1f21")
    args = parser.parse_args()
    load(args.env, args.model, args.run_id)

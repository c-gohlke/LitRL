from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

from huggingface_hub import HfApi

MODEL_REPO_TYPE = "model"


def deploy_model_card(root: Path, api: HfApi) -> None:
    """Upload the card shown on the front page of the model repository."""
    api.upload_file(
        repo_id=os.environ["HF_MODEL_REPO"],
        repo_type=MODEL_REPO_TYPE,
        path_in_repo="README.md",
        path_or_fileobj=root.joinpath("scripts", "huggingface", "model_card.md"),
        commit_message="Update model card",
    )


if __name__ == "__main__":
    import pyrootutils

    root = pyrootutils.setup_root(__file__)
    api = HfApi(token=os.environ.get("HUGGINGFACE_TOKEN"))
    deploy_model_card(root, api)

from typing import Any

import pytest
from huggingface_hub import HfApi

from litrl.common.huggingface import DEFAULT_MODEL_REPO
from litrl.common.load import load
from litrl.env.typing import PettingZooId
from litrl.model.typing import ModelId


class DownloadAttemptedError(Exception):
    pass


def test_load_defaults_to_the_public_model_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading a published model needs neither a token nor a repository in the environment."""
    monkeypatch.delenv("HF_MODEL_REPO", raising=False)
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)

    def refuse_download(_: HfApi, repo_id: str, **kwargs: Any) -> str:
        del kwargs
        raise DownloadAttemptedError(repo_id)

    monkeypatch.setattr(HfApi, "hf_hub_download", refuse_download)
    with pytest.raises(DownloadAttemptedError, match=DEFAULT_MODEL_REPO):
        load(env=PettingZooId.CONNECT_FOUR, model=ModelId.ALPHAGO, run_id="some-run")

from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub import HfApi

from litrl.common.huggingface import DEFAULT_MODEL_REPO
from litrl.common.hydra import get_config
from litrl.common.load import LEGACY_TARGET_ENTROPY_SCALE, _match_checkpoint_depth, _upgrade_legacy_config, load
from litrl.model.alphago.model import AlphaGo
from litrl.schema.model import NetworkType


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
        load(env="ConnectFour-v3", model="AlphaGo", run_id="some-run")


def test_legacy_config_gets_the_fields_it_predates() -> None:
    upgraded = _upgrade_legacy_config({"lr": 1e-4, "target_entropy": None})
    assert upgraded == {"lr": 1e-4, "target_entropy_scale": LEGACY_TARGET_ENTROPY_SCALE, "network": NetworkType.MLP}


def test_current_config_is_left_alone() -> None:
    fields = {"lr": 1e-4, "target_entropy_scale": 0.5, "network": NetworkType.CNN}
    assert _upgrade_legacy_config(fields) == fields


def test_config_depth_follows_the_stored_networks(tmp_path: Path) -> None:
    """A run saved while the networks ignored `n_hidden_layers` loads with the depth it really has."""
    stored = get_config("connect_four", "alphago", overrides=["model.cfg.n_hidden_layers=1"]).model.instantiate()
    assert isinstance(stored, AlphaGo)
    checkpoint_path = tmp_path / "model.pt"
    torch.save({"state_dict": stored.state_dict()}, checkpoint_path)
    claimed = get_config("connect_four", "alphago", overrides=["model.cfg.n_hidden_layers=2"]).model.instantiate()

    cfg = _match_checkpoint_depth(claimed.cfg, str(checkpoint_path))

    assert cfg.n_hidden_layers == 1
    AlphaGo(cfg).load_state_dict(stored.state_dict())

from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub import HfApi

from litrl.common.config import get_config
from litrl.model.alphago import model as alphago_model
from litrl.model.alphago.gen_dataset import gen_dataset
from litrl.model.alphago.model import AlphaGo
from litrl.model.make import make_model

N_STEPS = 4
DATASET = "mcts_experience/some-id/experience.pt"


@pytest.fixture()
def _no_dataset_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on any upload while no dataset repository is configured."""
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)

    def refuse_upload(*args: object, **kwargs: object) -> None:
        del args, kwargs
        pytest.fail("uploaded a dataset without a repository to upload to")

    monkeypatch.setattr(HfApi, "create_commit", refuse_upload)


@pytest.mark.usefixtures("_no_dataset_repo")
def test_dataset_is_generated_without_a_dataset_repo() -> None:
    experience = gen_dataset(buffer_size=N_STEPS)
    assert len(experience.to_tensordict()) == N_STEPS  # type: ignore[attr-defined]


@pytest.mark.usefixtures("_no_dataset_repo")
def test_training_data_is_generated_without_a_dataset_repo() -> None:
    overrides = [f"model.cfg.warm_start_steps={N_STEPS}", f"model.cfg.buffer.batch_size={N_STEPS}"]
    model = make_model(get_config("connect_four", "alphago", overrides=overrides).model)
    assert isinstance(model, AlphaGo)
    assert len(model.train_dataloader()) == N_STEPS


def test_training_data_is_read_from_the_configured_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    dataset_file = tmp_path.joinpath("experience.pt")
    torch.save(gen_dataset(buffer_size=N_STEPS + 1), dataset_file)
    monkeypatch.setenv("HF_DATASET_REPO", "someone/datasets")
    requested: list[tuple[str, str]] = []

    def download(repo_id: str, filename: str, **_: Any) -> str:
        requested.append((repo_id, filename))
        return str(dataset_file)

    monkeypatch.setattr(alphago_model, "hf_hub_download", download)
    monkeypatch.setattr(alphago_model, "gen_dataset", lambda **_: pytest.fail("generated a dataset"))
    overrides = [f"model.cfg.dataset={DATASET}", f"model.cfg.buffer.batch_size={N_STEPS}"]
    model = make_model(get_config("connect_four", "alphago", overrides=overrides).model)
    assert isinstance(model, AlphaGo)

    assert len(model.train_dataloader()) == N_STEPS + 1
    assert requested == [("someone/datasets", DATASET)]

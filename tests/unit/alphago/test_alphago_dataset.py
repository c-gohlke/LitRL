import pytest
from huggingface_hub import HfApi

from litrl.common.hydra import get_config
from litrl.model.alphago.gen_dataset import gen_dataset
from litrl.model.alphago.model import AlphaGo

N_STEPS = 4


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
    model = get_config("connect_four", "alphago", overrides=overrides).model.instantiate()
    assert isinstance(model, AlphaGo)
    assert len(model.train_dataloader()) == N_STEPS

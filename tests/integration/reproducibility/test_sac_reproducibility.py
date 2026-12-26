import torch

from litrl.common.config import get_config
from litrl.model.make import make_model
from litrl.model.sac.model import Sac

WARM_START_STEPS = 200


def warm_start_observations() -> torch.Tensor:
    overrides = [f"model.cfg.warm_start_steps={WARM_START_STEPS}", "model.cfg.buffer.batch_size=16"]
    model = make_model(get_config("sac_cartpole", overrides=overrides))
    assert isinstance(model, Sac)
    model.train_dataloader()
    return model.buffer.storage[:WARM_START_STEPS]["obs"].clone()  # type: ignore[no-any-return]


def test_warm_start_collects_the_same_experience_for_the_same_seed() -> None:
    assert torch.equal(warm_start_observations(), warm_start_observations())

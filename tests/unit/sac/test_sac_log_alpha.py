from typing import Any

import pytest
import torch

from litrl.common.hydra import get_config
from litrl.model.sac.model import Sac

TRAINED_LOG_ALPHA = -1.5


@pytest.fixture()
def sac() -> Sac[Any]:
    model = get_config("cartpole", "sac").model.instantiate()
    assert isinstance(model, Sac)
    return model


def test_log_alpha_is_a_trainable_parameter(sac: Sac[Any]) -> None:
    assert isinstance(sac.log_alpha, torch.nn.Parameter)
    assert sac.log_alpha.requires_grad
    assert any(parameter is sac.log_alpha for parameter in sac.parameters())
    *_, alpha_optimizer = sac.configure_optimizers()
    assert any(parameter is sac.log_alpha for group in alpha_optimizer.param_groups for parameter in group["params"])
    sac.teardown("fit")


def test_log_alpha_is_restored_from_a_checkpoint(sac: Sac[Any]) -> None:
    with torch.no_grad():
        sac.log_alpha.fill_(TRAINED_LOG_ALPHA)
    state_dict = sac.state_dict()
    assert "log_alpha" in state_dict

    restored = get_config("cartpole", "sac").model.instantiate()
    assert isinstance(restored, Sac)
    assert restored.alpha == pytest.approx(1)
    restored.load_state_dict(state_dict)
    assert restored.log_alpha.item() == pytest.approx(TRAINED_LOG_ALPHA)
    assert restored.alpha == pytest.approx(torch.tensor(TRAINED_LOG_ALPHA).exp().item())
    sac.teardown("fit")
    restored.teardown("fit")

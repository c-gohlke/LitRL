from pathlib import Path

import pytest
import torch
from lightning import Trainer

from litrl.common.config import ConfigId, get_config
from litrl.common.logger import LitRLLogger
from litrl.model.make import make_model
from litrl.model.sac.agents import SacStochasticAgent
from litrl.model.sac.masac import MaSac

SMALL_RUN = ["model.cfg.buffer.batch_size=16", "model.cfg.val_episodes=1"]
SMALL_MASAC_RUN = [*SMALL_RUN, "env.val_opponent.simulations=20"]
# Low enough that the first epoch's games always pass it: the second epoch is then played against a copy of the actor.
SELF_PLAY = "model.cfg.update_opponent_score=-2"
# An epoch is as long as the warm start, up to this many steps. They are enough for the 100 finished games the
# opponent update waits for: a game has at most 21 moves per player.
SELF_PLAY_STEPS = 2100


def weights_and_metrics(
    config: ConfigId, overrides: list[str], max_epochs: int, save_dir: Path
) -> dict[str, torch.Tensor]:
    """Train a model and return its weights together with the last logged metrics, validation rewards included."""
    model = make_model(get_config(config, overrides=overrides))
    trainer = Trainer(
        logger=LitRLLogger(save_dir=str(save_dir), log_model=False),
        accelerator="cpu",
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        max_epochs=max_epochs,
        limit_train_batches=SELF_PLAY_STEPS,
    )
    trainer.fit(model)
    if SELF_PLAY in overrides:
        assert isinstance(model, MaSac)
        assert isinstance(model.get_opponent(model.env), SacStochasticAgent)
    return {**trainer.callback_metrics, **{name: weights.clone() for name, weights in model.state_dict().items()}}


@pytest.mark.parametrize(
    ("config", "overrides", "max_epochs"),
    [
        pytest.param(
            "masac_connect_four",
            [*SMALL_MASAC_RUN, "model.cfg.warm_start_steps=200"],
            1,
            id="masac_random_opponent",
        ),
        pytest.param(
            "masac_connect_four",
            [*SMALL_MASAC_RUN, f"model.cfg.warm_start_steps={SELF_PLAY_STEPS}", SELF_PLAY],
            2,
            id="masac_self_play",
        ),
        pytest.param(
            "alphago_connect_four",
            [*SMALL_RUN, "model.cfg.warm_start_steps=50"],
            2,
            id="alphago",
        ),
    ],
)
def test_two_runs_with_the_same_seed_train_the_same_model(
    config: ConfigId,
    overrides: list[str],
    max_epochs: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)  # AlphaGo uploads the dataset it generates when this is set
    first = weights_and_metrics(config, overrides, max_epochs, tmp_path.joinpath("first"))
    second = weights_and_metrics(config, overrides, max_epochs, tmp_path.joinpath("second"))
    assert first.keys() == second.keys()
    different = [name for name, value in first.items() if not torch.equal(value, second[name])]
    assert different == []

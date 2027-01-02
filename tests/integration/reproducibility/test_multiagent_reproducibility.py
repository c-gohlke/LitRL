from pathlib import Path

import pytest
import torch
from lightning import Trainer

from litrl.common.config import ConfigId, get_config
from litrl.common.logger import LitRLLogger
from litrl.model.make import make_model
from litrl.model.phase_timer import SECONDS_PREFIX
from litrl.model.sac.agents import SacStochasticAgent
from litrl.model.sac.masac import MaSac

STEPS_PER_EPOCH = 50
SMALL_RUN = ["model.cfg.buffer.batch_size=16", "model.cfg.val_episodes=1"]
SMALL_MASAC_RUN = [*SMALL_RUN, "env.val_opponent.simulations=20", f"model.cfg.warm_start_steps={STEPS_PER_EPOCH}"]
# Lower than any reward: once the running training reward is full, the next epoch is played against a copy of the actor.
SELF_PLAY = "model.cfg.update_opponent_score=-2"


def weights_and_metrics(
    config: ConfigId, overrides: list[str], max_epochs: int, save_dir: Path
) -> dict[str, torch.Tensor]:
    """Train a model and return its weights together with the last logged metrics, validation rewards included."""
    model = make_model(get_config(config, overrides=overrides))
    if SELF_PLAY in overrides:
        assert isinstance(model, MaSac)
        # An epoch of this size finishes too few games to fill the running training reward.
        for _ in range(model.train_reward_metric.window):
            model.train_reward_metric.update(torch.tensor(1.0))
    trainer = Trainer(
        logger=LitRLLogger(save_dir=str(save_dir)),
        accelerator="cpu",
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        max_epochs=max_epochs,
        limit_train_batches=STEPS_PER_EPOCH,
    )
    trainer.fit(model)
    if isinstance(model, MaSac) and SELF_PLAY in overrides:
        assert isinstance(model.get_opponent(model.env), SacStochasticAgent)
    metrics = {name: value for name, value in trainer.callback_metrics.items() if not name.startswith(SECONDS_PREFIX)}
    return {**metrics, **{name: weights.clone() for name, weights in model.state_dict().items()}}


@pytest.mark.parametrize(
    ("config", "overrides", "max_epochs"),
    [
        pytest.param(
            ConfigId.MASAC_CONNECT_FOUR,
            SMALL_MASAC_RUN,
            1,
            id="masac_random_opponent",
        ),
        pytest.param(
            ConfigId.MASAC_CONNECT_FOUR,
            [*SMALL_MASAC_RUN, SELF_PLAY],
            2,
            id="masac_self_play",
        ),
        pytest.param(
            ConfigId.EXPERT_ITERATION_CONNECT_FOUR,
            [
                *SMALL_RUN,
                "model.cfg.warm_start_steps=50",
                "model.cfg.dataset_simulations=5",
                "model.cfg.self_play_games=2",
                "model.cfg.self_play_simulations=5",
                "model.cfg.val_self_play_games=2",
            ],
            2,
            id="expert_iteration",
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
    # Expert Iteration uploads the dataset it generates when this is set
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    first = weights_and_metrics(config, overrides, max_epochs, tmp_path.joinpath("first"))
    second = weights_and_metrics(config, overrides, max_epochs, tmp_path.joinpath("second"))
    assert first.keys() == second.keys()
    different = [name for name, value in first.items() if not torch.equal(value, second[name])]
    assert different == []

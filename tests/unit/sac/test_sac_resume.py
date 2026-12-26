from pathlib import Path
from typing import Any

import torch
from lightning import Trainer

from litrl.common.config import get_config
from litrl.common.huggingface import HuggingfaceCallback
from litrl.common.logger import LitRLLogger
from litrl.model.base_module import LitRLModule
from litrl.model.make import make_model
from litrl.model.sac.agents import SacStochasticAgent
from litrl.model.sac.masac import MaSac

WARM_START_STEPS = 50
STEPS_PER_EPOCH = 5
OVERRIDES = [
    f"model.cfg.warm_start_steps={WARM_START_STEPS}",
    "model.cfg.buffer.batch_size=16",
    "model.cfg.val_episodes=1",
]


def fit(model: LitRLModule[Any], tmp_path: Path, max_epochs: int, ckpt_path: str | None = None) -> str:
    """Train up to `max_epochs`, from the checkpoint if there is one, and return the path of the best checkpoint."""
    callback = HuggingfaceCallback(upload_model=False, upload_dataset=False, local_path=tmp_path)
    trainer = Trainer(
        callbacks=[callback],
        logger=LitRLLogger(save_dir=str(tmp_path.joinpath("mlruns"))),
        accelerator="cpu",
        max_epochs=max_epochs,
        limit_train_batches=STEPS_PER_EPOCH,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
    )
    trainer.fit(model, ckpt_path=ckpt_path, weights_only=False)
    return callback.best_model_path


def test_resumed_sac_run_keeps_its_replay_buffer(tmp_path: Path) -> None:
    cfg = get_config("sac_cartpole", overrides=OVERRIDES)
    first = make_model(cfg)
    checkpoint = fit(first, tmp_path.joinpath("first"), max_epochs=1)
    first_run_steps = WARM_START_STEPS + STEPS_PER_EPOCH
    assert len(first.buffer) == first_run_steps

    resumed = make_model(cfg)
    fit(resumed, tmp_path.joinpath("resumed"), max_epochs=2, ckpt_path=checkpoint)

    # One more epoch of experience on top of the first run's, and no second warm start.
    assert len(resumed.buffer) == first_run_steps + STEPS_PER_EPOCH
    for key in ("obs", "action", "reward"):
        assert torch.equal(resumed.buffer[:first_run_steps][key], first.buffer[:first_run_steps][key])


def test_resumed_masac_run_keeps_its_self_play_opponent(tmp_path: Path) -> None:
    cfg = get_config("masac_connect_four", overrides=OVERRIDES)
    first = make_model(cfg)
    assert isinstance(first, MaSac)
    first.update_actor(first.env)
    checkpoint = fit(first, tmp_path.joinpath("first"), max_epochs=1)
    first_opponent = first.get_opponent(first.env)
    assert isinstance(first_opponent, SacStochasticAgent)
    opponent_weights = first_opponent._actor.state_dict()
    trained_weights = torch.load(checkpoint, weights_only=False)["state_dict"]
    assert any(not torch.equal(weights, trained_weights[f"actor.{name}"]) for name, weights in opponent_weights.items())

    resumed = make_model(cfg)
    assert isinstance(resumed, MaSac)
    fit(resumed, tmp_path.joinpath("resumed"), max_epochs=2, ckpt_path=checkpoint)

    opponent = resumed.get_opponent(resumed.env)
    assert isinstance(opponent, SacStochasticAgent)
    for name, weights in opponent._actor.state_dict().items():
        assert torch.equal(weights, opponent_weights[name])


def test_resumed_masac_run_keeps_its_running_training_reward(tmp_path: Path) -> None:
    cfg = get_config("masac_connect_four", overrides=OVERRIDES)
    first = make_model(cfg)
    assert isinstance(first, MaSac)
    for reward in (1.0, 1.0, -1.0):
        first.train_reward_metric.update(torch.tensor(reward))
    checkpoint = fit(first, tmp_path.joinpath("first"), max_epochs=1)
    episodes_seen = first.train_reward_metric._num_vals_seen
    assert episodes_seen >= 3

    resumed = make_model(cfg)
    assert isinstance(resumed, MaSac)
    # The checkpoint is of the last epoch: the resumed run restores it and plays no further episode.
    fit(resumed, tmp_path.joinpath("resumed"), max_epochs=1, ckpt_path=checkpoint)

    assert resumed.train_reward_metric._num_vals_seen == episodes_seen
    assert resumed.train_reward_metric.compute() == first.train_reward_metric.compute()

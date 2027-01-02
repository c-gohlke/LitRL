from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub import HfApi
from lightning import Trainer

from litrl.common.config import ConfigId, get_config
from litrl.common.huggingface import HuggingfaceCallback
from litrl.common.load import load
from litrl.common.logger import LitRLLogger
from litrl.model.make import make_model
from litrl.model.sac.masac import MaSac
from litrl.model.typing import ModelId
from litrl.schema.callback import CheckpointMode, Metric

SAC_OVERRIDES = ["model.cfg.warm_start_steps=50", "model.cfg.buffer.batch_size=16", "model.cfg.val_episodes=1"]
RUNS = [
    pytest.param(ConfigId.SAC_CARTPOLE, ModelId.SAC, SAC_OVERRIDES, id="sac"),
    pytest.param(
        ConfigId.MASAC_CONNECT_FOUR,
        ModelId.MASAC,
        [*SAC_OVERRIDES, "env.val_opponent.simulations=10"],
        id="masac",
    ),
    pytest.param(
        ConfigId.EXPERT_ITERATION_CONNECT_FOUR,
        ModelId.EXPERT_ITERATION,
        [
            "model.cfg.warm_start_steps=20",
            "model.cfg.dataset_simulations=2",
            "model.cfg.self_play_games=1",
            "model.cfg.self_play_simulations=2",
            "model.cfg.val_self_play_games=1",
            "model.cfg.buffer.batch_size=4",
            "model.cfg.val_episodes=1",
            "model.cfg.val_opponents=[{agent: random, every_n_epochs: 1}]",
        ],
        id="expert_iteration",
    ),
]


@pytest.mark.parametrize(("config_id", "model_id", "overrides"), RUNS)
def test_published_model_holds_only_what_inference_loads(
    config_id: ConfigId,
    model_id: ModelId,
    overrides: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    cfg = get_config(config_id, overrides=overrides)
    trained: Any = make_model(cfg)  # each model builds its own actor and envs
    if isinstance(trained, MaSac):
        trained.update_actor(trained.env)  # a self-play opponent, as a run that beat its first opponent has
    callback = HuggingfaceCallback(
        mode=CheckpointMode.MAX, monitor=Metric.VAL_REWARD, upload_model=False, local_path=tmp_path
    )
    trainer = Trainer(
        callbacks=[callback],
        logger=LitRLLogger(save_dir=str(tmp_path.joinpath("mlruns"))),
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=5,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
    )
    trainer.fit(trained)
    callback.uploader.staging_dir = tmp_path
    callback.uploader.add_checkpoint(callback.best_model_path)
    callback.uploader.add_config()
    callback.uploader.add_env_config()
    files = [Path(str(operation.path_or_fileobj)) for operation in callback.uploader.model_operations]

    published: dict[str, Any] = torch.load(files[0], weights_only=False)
    assert set(published) == {"state_dict", "pytorch-lightning_version"}

    def download(_: HfApi, repo_id: str, filename: str) -> str:
        del repo_id
        return str(files[["model.pt", "model_config.yaml", "env_config.yaml"].index(Path(filename).name)])

    monkeypatch.setattr(HfApi, "hf_hub_download", download)
    loaded = load(cfg.env.id, model_id, "some-run")

    observations = torch.rand(32, *trained.val_env.observation_space.shape).flatten(1)
    with torch.no_grad():
        assert torch.equal(loaded.actor(observations), trained.actor(observations))

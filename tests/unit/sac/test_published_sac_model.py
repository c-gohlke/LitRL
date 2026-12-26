from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub import HfApi
from lightning import Trainer

from litrl.common.config import get_config
from litrl.common.huggingface import HuggingfaceCallback
from litrl.common.load import best_run_id, load
from litrl.common.logger import LitRLLogger
from litrl.env.connect_four import ConnectFour
from litrl.env.typing import PettingZooId
from litrl.model.make import make_model
from litrl.model.sac.agents import SacDeterministicAgent
from litrl.model.sac.masac import MaSac
from litrl.model.typing import ModelId

PREFERRED_ACTION = 5
N_ROWS = 6
RUN_DIR = "models/ConnectFour-v3/MaSac/best-run"


def masac() -> MaSac:
    overrides = ["model.cfg.warm_start_steps=50", "model.cfg.buffer.batch_size=16", "model.cfg.val_episodes=1"]
    model = make_model(get_config("masac_connect_four", overrides=overrides))
    assert isinstance(model, MaSac)
    return model


def serve(monkeypatch: pytest.MonkeyPatch, files: dict[str, Path]) -> None:
    def download(_: HfApi, repo_id: str, filename: str) -> str:
        del repo_id
        return str(files[filename])

    monkeypatch.setattr(HfApi, "hf_hub_download", download)


def test_best_run_is_the_one_with_the_highest_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results_path = tmp_path.joinpath("results.yaml")
    results_path.write_text("worse-run: 0.5\nbest-run: 1.0\n")
    serve(monkeypatch, {"models/ConnectFour-v3/MaSac/results.yaml": results_path})
    assert best_run_id(PettingZooId.CONNECT_FOUR, ModelId.MASAC) == "best-run"


def test_newest_run_is_the_best_of_equal_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results_path = tmp_path.joinpath("results.yaml")
    results_path.write_text("older-run: 1.0\nworse-run: 0.5\nnewer-run: 1.0\n")
    serve(monkeypatch, {"models/ConnectFour-v3/MaSac/results.yaml": results_path})
    assert best_run_id(PettingZooId.CONNECT_FOUR, ModelId.MASAC) == "newer-run"


def test_published_masac_run_loads_with_its_checkpoint_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    callback = HuggingfaceCallback(upload_model=False, upload_dataset=False, local_path=tmp_path)
    trainer = Trainer(
        callbacks=[callback],
        logger=LitRLLogger(save_dir=str(tmp_path.joinpath("mlruns"))),
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=5,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
    )
    trainer.fit(masac())
    callback.uploader.add_checkpoint(callback.best_model_path)
    callback.uploader.add_config()
    callback.uploader.add_env_config()
    checkpoint, config, env_config = callback.uploader.model_operations
    published_path = Path(str(checkpoint.path_or_fileobj))
    # The replay buffer stays out of the published model.
    assert published_path.stat().st_size < Path(callback.best_model_path).stat().st_size / 10
    files = {
        f"{RUN_DIR}/model.pt": published_path,
        f"{RUN_DIR}/model_config.yaml": Path(str(config.path_or_fileobj)),
        f"{RUN_DIR}/env_config.yaml": Path(str(env_config.path_or_fileobj)),
    }
    serve(monkeypatch, files)

    model = load(PettingZooId.CONNECT_FOUR, ModelId.MASAC, "best-run")

    assert isinstance(model, MaSac)
    saved: dict[str, Any] = torch.load(callback.best_model_path, weights_only=False)["state_dict"]
    for name, weights in model.actor.state_dict().items():
        assert torch.equal(weights.cpu(), saved[f"actor.{name}"].cpu())


def test_deterministic_agent_plays_the_actors_best_legal_move(connect_four: ConnectFour) -> None:
    actor = masac().actor
    output_layer = [module for module in actor.modules() if isinstance(module, torch.nn.Linear)][-1]
    with torch.no_grad():
        output_layer.weight.zero_()
        output_layer.bias.zero_()
        output_layer.bias[PREFERRED_ACTION] = 20
    agent = SacDeterministicAgent(actor)

    for _ in range(N_ROWS):
        assert agent.get_action(connect_four) == PREFERRED_ACTION
        connect_four.step(PREFERRED_ACTION)

    full_column_action = agent.get_action(connect_four)
    assert full_column_action != PREFERRED_ACTION
    assert connect_four.observe(connect_four.agent_selection)["action_mask"][full_column_action] == 1

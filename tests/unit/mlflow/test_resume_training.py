from pathlib import Path

import pytest

from litrl.common.config import get_config
from litrl.train import train

LAST_EPOCH = 1


def test_training_resumes_from_a_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for repo in ("HF_MODEL_REPO", "HF_DATASET_REPO"):
        monkeypatch.delenv(repo, raising=False)
    overrides = [
        f"trainer.logger.save_dir={tmp_path}",
        "trainer.limit_train_batches=5",
        "trainer.num_sanity_val_steps=0",
        "model.cfg.warm_start_steps=50",
        "model.cfg.buffer.batch_size=16",
        "model.cfg.val_episodes=1",
    ]
    train(get_config("sac_cartpole", [*overrides, "trainer.max_epochs=1"]))
    (checkpoint,) = tmp_path.glob("*/*/checkpoints/*.ckpt")

    train(get_config("sac_cartpole", [*overrides, f"trainer.max_epochs={LAST_EPOCH + 1}", f"load_path={checkpoint}"]))

    resumed = set(tmp_path.glob("*/*/checkpoints/*.ckpt")) - {checkpoint}
    assert any(f"epoch={LAST_EPOCH}" in path.name for path in resumed)

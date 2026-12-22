from pathlib import Path
from typing import Any

import pytest

from litrl.common.hydra import get_config
from litrl.model.sac.model import Sac

EPOCHS = [1, 3]


def test_validation_videos_are_named_after_their_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    model = get_config("cartpole", "sac").model.instantiate()
    assert isinstance(model, Sac)
    epoch_holder: dict[str, int] = {}
    monkeypatch.setattr(Sac, "current_epoch", property(lambda _: epoch_holder["epoch"]))

    episodes_between_videos = model.val_env.get_wrapper_attr("render_each_n_episodes")
    for epoch in EPOCHS:
        epoch_holder["epoch"] = epoch
        for _ in range(episodes_between_videos):
            model.validation_step(batch=None)
    video_folder: Any = model.val_env.get_wrapper_attr("video_folder")
    model.teardown("fit")

    videos = {path.name for path in Path(video_folder).glob("*.mp4")}
    assert {f"rl_video-epoch-{epoch}.mp4" for epoch in EPOCHS} <= videos

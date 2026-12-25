from pathlib import Path
from typing import Any

import pytest

from litrl.common.config import get_config
from litrl.model.make import make_model
from litrl.model.sac.model import Sac
from litrl.wrappers.validation_wrapper import RecordCustomVideo

EPOCHS = [1, 3]
VAL_EPISODES = 3


def test_validation_videos_are_named_after_their_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model(get_config("cartpole", "sac").model)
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


def test_validation_plays_the_configured_episodes_and_records_one(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model(get_config("cartpole", "sac", overrides=[f"model.cfg.val_episodes={VAL_EPISODES}"]).model)
    assert isinstance(model, Sac)
    episodes_before = model.val_env.get_wrapper_attr("episode_id")
    episode_rewards: list[float] = []
    env_step = model.val_env.step

    def collect_reward(action: Any) -> Any:
        step = env_step(action)
        if "episode" in step[-1]:
            episode_rewards.append(float(step[-1]["episode"]["r"]))
        return step

    monkeypatch.setattr(model.val_env, "step", collect_reward)
    videos: list[str] = []
    start_recording = RecordCustomVideo.start_recording

    def count_recording(self: RecordCustomVideo, video_name: str) -> None:
        videos.append(video_name)
        start_recording(self, video_name)

    monkeypatch.setattr(RecordCustomVideo, "start_recording", count_recording)

    reward = model.validation_step(batch=None)
    model.teardown("fit")

    assert model.val_env.get_wrapper_attr("episode_id") - episodes_before == VAL_EPISODES
    assert len(episode_rewards) == VAL_EPISODES
    assert float(reward) == pytest.approx(sum(episode_rewards) / VAL_EPISODES)
    assert len(videos) == 1


def test_validation_logs_the_reward_of_that_validation_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model(get_config("cartpole", "sac", overrides=[f"model.cfg.val_episodes={VAL_EPISODES}"]).model)
    assert isinstance(model, Sac)
    logged: list[float] = []
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: logged.append(float(args[1])))

    rewards = [float(model.validation_step(batch=None)) for _ in range(3)]
    model.teardown("fit")

    assert logged == rewards

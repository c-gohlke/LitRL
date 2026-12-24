from typing import Any

import pytest
import torch

from litrl.common.hydra import get_config
from litrl.model.alphago.model import AlphaGo
from litrl.schema.config import ConfigSchema
from litrl.schema.model import AlphaGoConfigSchema
from litrl.wrappers.validation_wrapper import RecordCustomVideo

LEARNING_RATE = 0.0123
DEFAULT_VAL_GAMES_PER_PAIRING = 10
VAL_GAMES_PER_PAIRING = 3


class TestAlphaGo:
    @pytest.fixture()
    def config_schema(self) -> ConfigSchema[Any]:
        return get_config("connect_four", "alphago", overrides=[f"model.cfg.lr={LEARNING_RATE}"])

    def test_optimizers_use_configured_learning_rate(self, config_schema: ConfigSchema[Any]) -> None:
        model = config_schema.model.instantiate()
        assert isinstance(model, AlphaGo)
        optimizers = model.configure_optimizers()
        assert isinstance(optimizers, tuple)
        assert len(optimizers) == 2
        for optimizer in optimizers:
            assert isinstance(optimizer, torch.optim.Adam)
            assert optimizer.defaults["lr"] == LEARNING_RATE


def test_alphago_config_sets_the_validation_games_per_pairing() -> None:
    cfg = get_config("connect_four", "alphago").model.cfg
    assert isinstance(cfg, AlphaGoConfigSchema)
    assert cfg.val_games_per_pairing == DEFAULT_VAL_GAMES_PER_PAIRING


def test_validation_plays_the_configured_games_per_pairing(monkeypatch: pytest.MonkeyPatch) -> None:
    overrides = [f"model.cfg.val_games_per_pairing={VAL_GAMES_PER_PAIRING}"]
    model = get_config("connect_four", "alphago", overrides=overrides).model.instantiate()
    assert isinstance(model, AlphaGo)
    logged: dict[str, float] = {}
    monkeypatch.setattr(model, "log", lambda name, value, **_: logged.update({name: float(value)}))
    games_before = model.val_env.get_wrapper_attr("episode_id")
    videos: list[str] = []
    start_recording = RecordCustomVideo.start_recording

    def count_recording(self: RecordCustomVideo, video_name: str) -> None:
        videos.append(video_name)
        start_recording(self, video_name)

    monkeypatch.setattr(RecordCustomVideo, "start_recording", count_recording)

    model.validation_step(None)

    pairings = len(model.opponents) * 2  # the actor and the critic each meet every opponent
    assert model.val_env.get_wrapper_attr("episode_id") - games_before == pairings * VAL_GAMES_PER_PAIRING
    assert len(videos) == len(set(videos)) == pairings
    assert -1 <= logged["val_reward"] <= 1

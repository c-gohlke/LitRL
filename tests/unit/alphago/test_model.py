from typing import Any

import pytest
import torch
from pydantic import ValidationError

from litrl.common.config import get_config
from litrl.model.alphago.model import AlphaGo
from litrl.model.make import make_model
from litrl.schema.config import ConfigSchema
from litrl.wrappers.validation_wrapper import RecordCustomVideo

LEARNING_RATE = 0.0123
DEFAULT_VAL_EPISODES = 10
VAL_EPISODES = 3


class TestAlphaGo:
    @pytest.fixture()
    def config_schema(self) -> ConfigSchema[Any]:
        return get_config("alphago_connect_four", overrides=[f"model.cfg.lr={LEARNING_RATE}"])

    def test_optimizers_use_configured_learning_rate(self, config_schema: ConfigSchema[Any]) -> None:
        model = make_model(config_schema)
        assert isinstance(model, AlphaGo)
        optimizers = model.configure_optimizers()
        assert isinstance(optimizers, tuple)
        assert len(optimizers) == 2
        for optimizer in optimizers:
            assert isinstance(optimizer, torch.optim.Adam)
            assert optimizer.defaults["lr"] == LEARNING_RATE


def test_alphago_config_sets_the_validation_episodes() -> None:
    cfg = get_config("alphago_connect_four").model.cfg
    assert cfg.val_episodes == DEFAULT_VAL_EPISODES


@pytest.mark.parametrize("setting", ["warm_start_steps", "val_opponents"])
def test_alphago_setting_cannot_be_left_empty(setting: str) -> None:
    with pytest.raises(ValidationError):
        get_config("alphago_connect_four", overrides=[f"model.cfg.{setting}=null"])


def test_validation_opponents_come_from_the_config() -> None:
    model = make_model(get_config("alphago_connect_four"))
    assert isinstance(model, AlphaGo)
    assert list(model.opponents) == ["mcts_10", "random"]

    overrides = ["model.cfg.val_opponents=[{agent: mcts, simulations: 3}]"]
    model = make_model(get_config("alphago_connect_four", overrides=overrides))
    assert isinstance(model, AlphaGo)
    assert list(model.opponents) == ["mcts_3"]
    assert str(model.opponents["mcts_3"]).startswith("MCTSAgent|simulations=3,")


def test_validation_plays_the_configured_games_per_pairing(monkeypatch: pytest.MonkeyPatch) -> None:
    overrides = [f"model.cfg.val_episodes={VAL_EPISODES}"]
    model = make_model(get_config("alphago_connect_four", overrides=overrides))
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
    assert model.val_env.get_wrapper_attr("episode_id") - games_before == pairings * VAL_EPISODES
    assert len(videos) == len(set(videos)) == pairings
    assert -1 <= logged["val_reward"] <= 1


def test_validation_plays_both_seats_in_the_same_order_every_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model(get_config("alphago_connect_four", overrides=["model.cfg.val_episodes=6"]))
    assert isinstance(model, AlphaGo)
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    seats: list[bool] = []
    reset = model.val_env.reset

    def record_seat(**kwargs: Any) -> Any:
        result = reset(**kwargs)
        seats.append(model.val_env.get_wrapper_attr("_agent_started"))
        return result

    monkeypatch.setattr(model.val_env, "reset", record_seat)

    model.validation_step(None)
    first_validation = list(seats)
    seats.clear()
    model.validation_step(None)

    assert set(first_validation) == {True, False}
    assert seats == first_validation


@pytest.mark.parametrize(
    "override",
    ["model.cfg.network=cnn", "model.cfg.val_opponents=[{agent: random}, {agent: random}]"],
)
def test_alphago_rejects_a_setting_it_cannot_honour(override: str) -> None:
    with pytest.raises(ValidationError):
        get_config("alphago_connect_four", overrides=[override])

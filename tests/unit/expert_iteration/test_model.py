import math
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.selection import UcbSelection
from litrl.common.config import ConfigId, get_config
from litrl.env.env import Env
from litrl.model.expert_iteration.model import ExpertIteration
from litrl.model.make import make_model
from litrl.schema.config import ConfigSchema

LEARNING_RATE = 0.0123
DEFAULT_VAL_EPISODES = 25
VAL_EPISODES = 3
SMALL_OPPONENTS = (
    "model.cfg.val_opponents=[{agent: random, every_n_epochs: 1}, "
    "{agent: mcts, every_n_epochs: 10, simulations: 3, exploration: 1.0}]"
)


class TestExpertIteration:
    @pytest.fixture()
    def config_schema(self) -> ConfigSchema[Any]:
        return get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=[f"model.cfg.lr={LEARNING_RATE}"])

    def test_optimizers_use_configured_learning_rate(self, config_schema: ConfigSchema[Any]) -> None:
        model = make_model(config_schema)
        assert isinstance(model, ExpertIteration)
        optimizers = model.configure_optimizers()
        assert isinstance(optimizers, tuple)
        assert len(optimizers) == 2
        for optimizer in optimizers:
            assert isinstance(optimizer, torch.optim.Adam)
            assert optimizer.defaults["lr"] == LEARNING_RATE


def test_expert_iteration_config_sets_the_validation_episodes() -> None:
    cfg = get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR).model.cfg
    assert cfg.val_episodes == DEFAULT_VAL_EPISODES


@pytest.mark.parametrize(
    "setting",
    [
        "warm_start_steps",
        "dataset_simulations",
        "dataset_exploration",
        "self_play_games",
        "self_play_simulations",
        "val_self_play_games",
        "self_play_selection",
        "self_play_exploration",
        "self_play_prior_temperature",
        "val_opponents",
    ],
)
def test_expert_iteration_setting_cannot_be_left_empty(setting: str) -> None:
    with pytest.raises(ValidationError):
        get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=[f"model.cfg.{setting}=null"])


def test_validation_opponents_come_from_the_config() -> None:
    model = make_model(get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR))
    assert isinstance(model, ExpertIteration)
    assert list(model.opponents) == ["mcts_10", "mcts_250", "random"]

    overrides = ["model.cfg.val_opponents=[{agent: mcts, every_n_epochs: 1, simulations: 3, exploration: 2.5}]"]
    model = make_model(get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=overrides))
    assert isinstance(model, ExpertIteration)
    assert list(model.opponents) == ["mcts_3"]
    opponent = model.opponents["mcts_3"]
    assert str(opponent).startswith("MCTSAgent|simulations=3,")
    assert isinstance(opponent, MCTSAgent)
    assert isinstance(opponent._cfg.selection, UcbSelection)
    assert opponent._cfg.selection.exploration_coef == 2.5


def test_validation_plays_the_configured_games_per_pairing(monkeypatch: pytest.MonkeyPatch) -> None:
    overrides = [f"model.cfg.val_episodes={VAL_EPISODES}", "model.cfg.val_self_play_games=0", SMALL_OPPONENTS]
    model = make_model(get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=overrides))
    assert isinstance(model, ExpertIteration)
    monkeypatch.setattr(ExpertIteration, "current_epoch", 9)  # an epoch that plays every opponent
    logged: dict[str, float] = {}
    monkeypatch.setattr(model, "log", lambda name, value, **_: logged.update({name: float(value)}))
    games: list[bool] = []
    reset = model.val_env.reset

    def count_game(**kwargs: Any) -> Any:
        games.append(True)
        return reset(**kwargs)

    monkeypatch.setattr(model.val_env, "reset", count_game)
    videos: list[str] = []
    start_recording = Env.start_recording

    def count_recording(self: Env[Any, Any], video_name: str) -> None:
        videos.append(video_name)
        start_recording(self, video_name)

    monkeypatch.setattr(Env, "start_recording", count_recording)

    model.validation_step(None)

    pairings = len(model.opponents) * 2  # the actor and the critic each meet every opponent
    assert len(games) == pairings * VAL_EPISODES
    assert len(videos) == len(set(videos)) == pairings
    assert -1 <= logged["val_reward"] <= 1


def test_validation_logs_the_losses_on_self_play_games_it_does_not_store(monkeypatch: pytest.MonkeyPatch) -> None:
    overrides = [
        "model.cfg.val_self_play_games=2",
        "model.cfg.self_play_simulations=10",
        "model.cfg.val_episodes=1",
        "model.cfg.val_opponents=[{agent: random, every_n_epochs: 1}]",
    ]
    model = make_model(get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=overrides))
    assert isinstance(model, ExpertIteration)
    logged: dict[str, float] = {}
    monkeypatch.setattr(model, "log", lambda name, value, **_: logged.update({name: float(value)}))

    model.validation_step(None)

    # Untrained networks: the actor is about as wrong as a uniform guess over 7 columns, the critic in the value range.
    assert logged["val_actor_loss"] == pytest.approx(math.log(7), abs=0.5)
    assert 0 < logged["val_critic_loss"] <= 1
    assert len(model.buffer) == 0


def test_validation_alternates_the_seats_in_every_pairing_and_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    overrides = ["model.cfg.val_episodes=6", "model.cfg.val_self_play_games=0", SMALL_OPPONENTS]
    model = make_model(get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=overrides))
    assert isinstance(model, ExpertIteration)
    monkeypatch.setattr(ExpertIteration, "current_epoch", 9)  # an epoch that plays every opponent
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    seats: list[bool] = []
    val_env: Any = model.val_env
    reset = val_env.reset

    def record_seat(**kwargs: Any) -> Any:
        result = reset(**kwargs)
        seats.append(val_env._agent_started)
        return result

    monkeypatch.setattr(model.val_env, "reset", record_seat)

    model.validation_step(None)
    first_validation = list(seats)
    seats.clear()
    model.validation_step(None)

    pairings = len(model.opponents) * 2
    assert first_validation == [True, False, True, False, True, False] * pairings
    assert seats == first_validation


def test_validation_logs_the_reward_in_each_seat_and_the_mean_reward(monkeypatch: pytest.MonkeyPatch) -> None:
    overrides = [
        "model.cfg.val_episodes=6",
        "model.cfg.val_opponents=[{agent: random, every_n_epochs: 1}, "
        "{agent: mcts, every_n_epochs: 1, simulations: 3, exploration: 1.0}]",
    ]
    model = make_model(get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=overrides))
    assert isinstance(model, ExpertIteration)
    logged: dict[str, float] = {}
    monkeypatch.setattr(model, "log", lambda name, value, **_: logged.update({name: float(value)}))
    val_env: Any = model.val_env
    # The agent wins the games it opens; of the others it draws one and loses the rest.
    replies = iter([0.0, -1.0, -1.0] * 4)
    monkeypatch.setattr(
        model, "_play_validation_game", lambda _: 1.0 if val_env.agent_seat == "player_0" else next(replies)
    )

    model.validation_step(None)

    pairings = [f"{agent}_{{}}_{opponent}" for agent in ("actor", "critic") for opponent in ("random", "mcts_3")]
    for pairing in pairings:
        assert logged[pairing.format("reward") + "_player_0"] == 1
        assert logged[pairing.format("reward") + "_player_1"] == pytest.approx(-2 / 3)  # a draw counts as 0
    rewards = [logged[pairing.format("reward")] for pairing in pairings]
    assert rewards == pytest.approx([1 / 6] * len(pairings))  # the mean of both seats
    assert logged["val_reward"] == pytest.approx(1 / 6)


def test_mean_rewards_are_logged_only_when_every_opponent_played(monkeypatch: pytest.MonkeyPatch) -> None:
    random_opponent = "{agent: random, every_n_epochs: 1}"
    mcts_opponent = "{agent: mcts, every_n_epochs: 3, simulations: 3, exploration: 1.0}"
    overrides = [
        "model.cfg.val_episodes=2",
        "model.cfg.val_self_play_games=0",
        f"model.cfg.val_opponents=[{random_opponent}, {mcts_opponent}]",
    ]
    model = make_model(get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=overrides))
    assert isinstance(model, ExpertIteration)
    val_env: Any = model.val_env
    monkeypatch.setattr(
        model, "_play_validation_game", lambda _: 1.0 if val_env.opponent is model.opponents["random"] else -0.5
    )
    for epoch in range(6):
        logged: dict[str, float] = {}
        monkeypatch.setattr(ExpertIteration, "current_epoch", epoch)
        monkeypatch.setattr(model, "log", lambda name, value, logged=logged, **_: logged.update({name: float(value)}))

        model.validation_step(None)

        assert logged["actor_reward_random"] == logged["critic_reward_random"] == 1
        if epoch in {2, 5}:
            assert logged["actor_reward_mcts_3"] == logged["critic_reward_mcts_3"] == -0.5
            assert logged["val_reward"] == logged["actor_reward"] == logged["critic_reward"] == 0.25
        else:
            assert not {"actor_reward_mcts_3", "val_reward", "actor_reward", "critic_reward"} & logged.keys()


@pytest.mark.parametrize(
    "override",
    [
        "model.cfg.network=cnn",
        "model.cfg.val_opponents=[{agent: random, every_n_epochs: 1}, {agent: random, every_n_epochs: 1}]",
        "model.cfg.val_opponents=[{agent: random}]",
    ],
)
def test_expert_iteration_rejects_a_setting_it_cannot_honour(override: str) -> None:
    with pytest.raises(ValidationError):
        get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=[override])

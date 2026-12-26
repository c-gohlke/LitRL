from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import (
    FrameStackObservation,
    GrayscaleObservation,
    RecordEpisodeStatistics,
    ResizeObservation,
)
from loguru import logger

from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfigBuilder
from litrl.common.agent import Agent, RandomMultiAgent
from litrl.env.connect_four import ConnectFour
from litrl.env.typing import GYM_IDS, PETTINGZOO_IDS, GymId, PettingZooId, SingleAgentEnv
from litrl.env.unit_commitment import UnitCommitment
from litrl.schema.agent import OpponentAgent
from litrl.wrappers import StaticOpponentWrapper, ValidationWrapper

if TYPE_CHECKING:
    from litrl.schema.agent import OpponentSchema
    from litrl.schema.env import EnvSchema


def make_multiagent(
    id: PettingZooId,  # noqa: A002
    **kwargs: Any,
) -> ConnectFour:
    kwargs.pop("opponent", None)
    kwargs.pop("val", None)
    if id not in PETTINGZOO_IDS:
        msg = f"Unsupported multiagent environment: {id}"
        raise NotImplementedError(msg)
    return ConnectFour(**kwargs)


def make(
    id: GymId | PettingZooId,  # noqa: A002
    *,
    val: bool = False,
    **kwargs: Any,
) -> gym.Env[Any, Any]:
    if id not in [*GYM_IDS, *PETTINGZOO_IDS]:
        msg = f"Unsupported multiagent environment: {id}"
        raise NotImplementedError(msg)
    logger.debug(f"Creating environment: {id} with kwargs {kwargs}")
    render_mode = kwargs.pop("render_mode", "rgb_array") if val else kwargs.pop("render_mode", None)
    render_each_n_episodes = kwargs.pop("render_each_n_episodes", 1)
    opponent = kwargs.pop("opponent", None)
    env: gym.Env[Any, Any]
    if id == "CartPole-v1":
        env = gym.make(id="CartPole-v1", render_mode=render_mode, **kwargs)
    elif id == "BreakoutNoFrameskip-v4":
        # Imported here: stable-baselines3 takes seconds to import and only Atari needs it.
        from stable_baselines3.common import atari_wrappers

        env = gym.make("BreakoutNoFrameskip-v4", render_mode=render_mode, **kwargs)
        env = atari_wrappers.NoopResetEnv(env, noop_max=30)
        env = atari_wrappers.MaxAndSkipEnv(env, skip=4)
        env = atari_wrappers.EpisodicLifeEnv(env)
        if "FIRE" in env.unwrapped.get_action_meanings():  # type: ignore[attr-defined]
            env = atari_wrappers.FireResetEnv(env)
        env = atari_wrappers.ClipRewardEnv(env)
        env = ResizeObservation(env, (84, 84))
        env = GrayscaleObservation(env)
        env = FrameStackObservation(env, stack_size=4)
    elif id == "ConnectFour-v3":
        env = StaticOpponentWrapper(
            make_multiagent("ConnectFour-v3", render_mode=render_mode, **kwargs),
            opponent=opponent,
        )
    elif id == "LunarLander-v2":
        # Gymnasium 1.x only ships v3; "LunarLander-v2" stays as the LitRL id (configs, model repo paths).
        env = gym.make(id="LunarLander-v3", render_mode=render_mode, **kwargs)
    elif id == "UnitCommitment-v0":
        env = UnitCommitment(render_mode=render_mode, **kwargs)
    else:
        message = f"Unsupported environment: {id}"
        raise ValueError(message)
    env = RecordEpisodeStatistics(env=env)
    if val:
        env = ValidationWrapper(env=env, render_each_n_episodes=render_each_n_episodes)
    return env


def make_opponent(cfg: OpponentSchema, seed: int) -> Agent[Any, Any]:
    match cfg.agent:
        case OpponentAgent.RANDOM:
            return RandomMultiAgent(np.random.default_rng(seed))
        case OpponentAgent.MCTS:
            return MCTSAgent(MCTSConfigBuilder().set_seed(seed).set_simulations(cfg.simulations).build())


def make_env(cfg: EnvSchema, *, val: bool, opponent_seed: int) -> SingleAgentEnv[Any, Any]:
    """Create the env to train on, or the one to validate on."""
    opponent = cfg.val_opponent if val else cfg.opponent
    env = make(
        cfg.id,
        val=val,
        opponent=None if opponent is None else make_opponent(opponent, opponent_seed),
        render_each_n_episodes=cfg.render_each_n_episodes,
    )
    return cast(SingleAgentEnv[Any, Any], env)

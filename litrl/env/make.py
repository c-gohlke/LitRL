from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import FrameStackObservation, GrayscaleObservation, ResizeObservation
from loguru import logger

from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.common.agent import Agent, RandomMultiAgent
from litrl.env.connect_four import ConnectFour
from litrl.env.env import Env, GymEnv
from litrl.env.static_opponent import StaticOpponentEnv
from litrl.env.typing import GYM_IDS, PETTINGZOO_IDS, GymId, PettingZooId, SingleAgentEnv
from litrl.schema.agent import OpponentAgent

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
) -> Env[Any, Any]:
    if id not in [*GYM_IDS, *PETTINGZOO_IDS]:
        msg = f"Unsupported multiagent environment: {id}"
        raise NotImplementedError(msg)
    logger.debug(f"Creating environment: {id} with kwargs {kwargs}")
    render_mode = kwargs.pop("render_mode", "rgb_array") if val else kwargs.pop("render_mode", None)
    render_each_n_episodes = kwargs.pop("render_each_n_episodes", 1)
    video_each_n_episodes = render_each_n_episodes if val else None
    opponent = kwargs.pop("opponent", None)
    env: gym.Env[Any, Any]
    match id:
        case "ConnectFour-v3":
            return StaticOpponentEnv(
                make_multiagent("ConnectFour-v3", render_mode=render_mode, **kwargs),
                opponent,
                video_each_n_episodes,
            )
        case "CartPole-v1":
            env = gym.make(id="CartPole-v1", render_mode=render_mode, **kwargs)
        case "BreakoutNoFrameskip-v4":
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
        case "LunarLander-v2":
            # Gymnasium 1.x only ships v3; "LunarLander-v2" stays as the LitRL id (configs, model repo paths).
            env = gym.make(id="LunarLander-v3", render_mode=render_mode, **kwargs)
        case _:
            message = f"Unsupported environment: {id}"
            raise ValueError(message)
    return GymEnv(env, video_each_n_episodes)


def make_opponent(cfg: OpponentSchema, seed: int) -> Agent[Any, Any]:
    match cfg.agent:
        case OpponentAgent.RANDOM:
            return RandomMultiAgent(np.random.default_rng(seed))
        case OpponentAgent.MCTS:
            return MCTSAgent(
                MCTSConfig(
                    simulations=cfg.simulations,
                    evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(seed))),
                ),
            )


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

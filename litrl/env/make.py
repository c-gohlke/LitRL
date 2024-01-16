from typing import Any

import gymnasium as gym
import stable_baselines3.common.atari_wrappers as sb3_wrappers
from gym.wrappers.frame_stack import FrameStack
from gym.wrappers.gray_scale_observation import GrayScaleObservation
from gym.wrappers.resize_observation import ResizeObservation
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from loguru import logger
from stable_baselines3.common.atari_wrappers import ClipRewardEnv, EpisodicLifeEnv, MaxAndSkipEnv, NoopResetEnv

from litrl.env.connect_four import ConnectFour
from litrl.env.typing import EnvId, MultiAgentId
from litrl.wrappers import ClipRewardWrapper, StaticOpponentWrapper, ValidationWrapper


def make_multiagent(
    id: MultiAgentId,  # noqa: A002
    **kwargs: Any,
) -> ConnectFour:
    if id != "connect_four":
        msg = f"Unsupported multiagent environment: {id}"
        raise NotImplementedError(msg)
    return ConnectFour(**kwargs)


def make(
    id: EnvId,  # noqa: A002
    *,
    val: bool = False,
    **kwargs: Any,
) -> gym.Env[Any, Any]:
    logger.debug(f"Creating environment: {id}")
    render_mode = "rgb_array" if val else kwargs.pop("render_mode", None)
    render_each_n_episodes = kwargs.pop("render_each_n_episodes", 1)
    opponent = kwargs.pop("opponent", None)
    env: gym.Env[Any, Any]
    match id:
        case "cartpole":
            env = gym.make(id="CartPole-v1", render_mode=render_mode, **kwargs)
        case "breakout":
            env = gym.make("BreakoutNoFrameskip-v4", render_mode=render_mode, **kwargs)
            env = NoopResetEnv(env, noop_max=30)
            env = MaxAndSkipEnv(env, skip=4)
            env = EpisodicLifeEnv(env)
            if "FIRE" in env.unwrapped.get_action_meanings():  # type: ignore[attr-defined]
                env = sb3_wrappers.FireResetEnv(env)
            env = ClipRewardEnv(env)
            env = ResizeObservation(env, (84, 84))  # type: ignore[arg-type]
            env = GrayScaleObservation(env)
            env = FrameStack(env, 4)
        case "connect_four":
            env = StaticOpponentWrapper(
                make_multiagent("connect_four", render_mode=render_mode, **kwargs),
                opponent=opponent,
            )
        case "lunar_lander":
            env = ClipRewardWrapper(
                env=gym.make(id="LunarLander-v2", render_mode=render_mode, **kwargs),
                min_reward=-1,
            )
        case _:
            message = f"Unsupported environment: {id}"
            raise ValueError(message)
    env = RecordEpisodeStatistics(env=env)
    if val:
        env = ValidationWrapper(env=env, render_each_n_episodes=render_each_n_episodes)
    return env

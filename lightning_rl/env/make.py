import gymnasium as gym
from loguru import logger
from lightning_rl.wrappers import ValidationWrapper, OpponentWrapper, ClipRewardWrapper
from lightning_rl.wrappers.opponent_wrapper import StochasticActor
from gym.wrappers import RecordEpisodeStatistics
from pettingzoo.classic.connect_four_v3 import env as connect_four

def make(id: str, *, val: bool = False, **kwargs)->gym.Env:
    logger.debug(f"Creating environment: {id}")
    render_mode = "rgb_array" if val else kwargs.pop("render_mode", None)
    match id:
        case "CartPole-v1":
            env = gym.make("CartPole-v1", render_mode=render_mode, **kwargs)
        case "ConnectFour-v3":
            env = OpponentWrapper(connect_four(render_mode=render_mode, **kwargs), opponent=StochasticActor())
        case "LunarLander-v2":
            env = ClipRewardWrapper(gym.make("LunarLander-v2", render_mode=render_mode, **kwargs), min_reward=-1)
        case _:
            raise ValueError(f"Unsupported environment: {id}")
    if val:
        env = ValidationWrapper(env)
    else:
        env = RecordEpisodeStatistics(env)
    return env
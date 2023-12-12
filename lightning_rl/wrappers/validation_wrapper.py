from datetime import datetime

import gymnasium as gym
from dateutil import tz
from gymnasium.core import Wrapper
from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo

from lightning_rl.wrappers.opponent_wrapper import OpponentWrapper


class ValidationWrapper(Wrapper):
    def __init__(self, env: gym.Env | OpponentWrapper):
        def episode_trigger(episode: int) -> bool:
            del episode
            return True

        super().__init__(
            RecordVideo(
                env=RecordEpisodeStatistics(env),
                video_folder=f"temp/{env}/{datetime.now(tz.UTC)}",
                episode_trigger=episode_trigger,
                disable_logger=True,
            )
        )

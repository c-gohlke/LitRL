from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from dateutil import tz
from gymnasium.core import Wrapper
from gymnasium.wrappers import RecordVideo

from litrl.env.typing import ActType, ObsType
from litrl.wrappers.static_opponent_wrapper import AgentType, StaticOpponentWrapper

if TYPE_CHECKING:
    import gymnasium as gym

# Gymnasium's own WrapperObsType/WrapperActType carry defaults, which cannot precede ObsType/ActType in Generic.
WrapperObsType = TypeVar("WrapperObsType")
WrapperActType = TypeVar("WrapperActType")


class RecordCustomVideo(RecordVideo[Any, Any]):
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
        """Reset the environment and name the next video from the `name_prefix` and `epoch` options.

        The `record` option set to False keeps the next episode out of the videos.
        """
        name_prefix, epoch, record = "rl_video", 0, True
        if options is not None:
            name_prefix = options.pop("name_prefix", name_prefix)
            epoch = options.pop("epoch", epoch)
            record = options.pop("record", record)
        observations = self.env.reset(seed=seed, options=options)
        self.episode_id += 1

        if self.recording:
            self.stop_recording()
        if record and self.episode_trigger is not None and self.episode_trigger(self.episode_id):
            self.start_recording(f"{name_prefix}-epoch-{epoch}")
            self._capture_frame()
        return observations


class ValidationWrapper(
    Wrapper[WrapperObsType, WrapperActType, ObsType, ActType],
    Generic[AgentType, WrapperObsType, WrapperActType, ObsType, ActType],
):
    def __init__(
        self,
        env: gym.Env[ObsType, ActType] | StaticOpponentWrapper[ObsType, ActType, AgentType],
        render_each_n_episodes: int,
        video_folder: str | None = None,
    ) -> None:
        self.render_each_n_episodes = render_each_n_episodes
        self.video_folder = (
            video_folder
            if video_folder is not None
            else Path(
                "temp",
                "videos",
                str(env.unwrapped.__class__.__name__),
                datetime.now(tz.UTC).strftime("%Y-%m-%d_%H-%M-%S-%Z"),
            )
        )

        def episode_trigger(episode: int) -> bool:
            return episode % self.render_each_n_episodes == 0

        super().__init__(
            RecordCustomVideo(
                env=env,
                video_folder=str(self.video_folder),
                episode_trigger=episode_trigger,
                disable_logger=True,
            ),
        )

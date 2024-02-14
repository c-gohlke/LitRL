from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic

from dateutil import tz
from gymnasium.core import Wrapper, WrapperActType, WrapperObsType
from gymnasium.wrappers.monitoring.video_recorder import VideoRecorder
from gymnasium.wrappers.record_video import RecordVideo

from litrl.env.typing import ActType, ObsType
from litrl.wrappers.static_opponent_wrapper import AgentType, StaticOpponentWrapper

if TYPE_CHECKING:
    import gymnasium as gym


class RecordCustomVideo(RecordVideo):
    def reset(self, options: dict[str, str] | None, **kwargs: Any) -> Any:  # type: ignore[override]
        """Reset the environment using kwargs and then starts recording if video enabled."""
        if options is not None:
            self.video_name = f"{options.pop('name_prefix', 'rl_video')}-epoch-{options.pop('epoch', 0)}"
        else:
            self.video_name = "rl_video-epoch-0"
        observations = self.env.reset(**kwargs)
        self.terminated = False
        self.truncated = False
        if self.recording:
            if self.video_recorder is None:
                raise ValueError
            self.video_recorder.recorded_frames = []
            self.video_recorder.capture_frame()
            self.recorded_frames += 1
            if self.video_length > 0 and self.recorded_frames > self.video_length:
                self.close_video_recorder()
        elif self._video_enabled():
            self.start_video_recorder()
        return observations

    def start_video_recorder(self) -> None:
        """Start the video recorder using :class:`video_recorder.VideoRecorder`."""
        self.close_video_recorder()

        base_path = Path(self.video_folder).joinpath(self.video_name)
        self.video_recorder = VideoRecorder(
            env=self.env,
            base_path=str(base_path),
            metadata={"step_id": self.step_id, "episode_id": self.episode_id},
            disable_logger=self.disable_logger,
        )

        self.video_recorder.capture_frame()
        self.recorded_frames = 1
        self.recording = True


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

from __future__ import annotations

from abc import abstractmethod
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, SupportsFloat

import gymnasium as gym
from dateutil import tz

from litrl.env.typing import ActType, MultiAgentEnv, ObsType

if TYPE_CHECKING:
    from gymnasium.spaces import Space


class Env(gym.Env[ObsType, ActType]):
    """Single-agent environment that holds the environment the game is played on.

    The last step of an episode reports the episode's return and length in `info["episode"]`.
    With `render_each_n_episodes`, one episode out of that many is recorded to a video in `video_folder`.
    """

    env: gym.Env[Any, Any] | MultiAgentEnv[Any, Any, Any]

    def __init__(
        self,
        env: gym.Env[Any, Any] | MultiAgentEnv[Any, Any, Any],
        action_space: Space[ActType],
        observation_space: Space[ObsType],
        render_each_n_episodes: int | None,
    ) -> None:
        self.env = env
        self.action_space = action_space
        self.observation_space = observation_space
        self.render_mode = env.render_mode
        self.metadata = env.metadata
        self.render_each_n_episodes = render_each_n_episodes
        self.video_folder = Path(
            "temp",
            "videos",
            type(env.unwrapped).__name__,
            datetime.now(tz.UTC).strftime("%Y-%m-%d_%H-%M-%S-%Z"),
        )
        self.episode_id = -1
        self.recording = False
        self._video_name: str
        self._frames: list[Any] = []
        self._episode_return = 0.0
        self._episode_length = 0

    @abstractmethod
    def _reset(self, seed: int | None, options: dict[str, Any]) -> tuple[ObsType, dict[str, Any]]:
        """Start a new episode on the held environment."""

    @abstractmethod
    def _step(self, action: ActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """Play `action` on the held environment."""

    @property
    def unwrapped(self) -> Any:
        """The environment the game is played on, without anything that was put around it."""
        return self.env.unwrapped

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        """Start a new episode, and its video when it is this episode's turn to be recorded.

        The `name_prefix` and `epoch` options name the video. The `record` option set to False keeps the
        episode out of the videos.
        """
        super().reset(seed=seed)
        options = dict(options or {})
        name_prefix = options.pop("name_prefix", "rl_video")
        epoch = options.pop("epoch", 0)
        record = options.pop("record", True)
        if self.recording:
            self.stop_recording()
        obs, info = self._reset(seed, options)
        self.episode_id += 1
        self._episode_return = 0.0
        self._episode_length = 0
        if record and self.render_each_n_episodes is not None and self.episode_id % self.render_each_n_episodes == 0:
            self.start_recording(f"{name_prefix}-epoch-{epoch}")
        return obs, info

    def step(self, action: ActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self._step(action)
        self._episode_return += float(reward)
        self._episode_length += 1
        if terminated or truncated:
            info["episode"] = {"r": self._episode_return, "l": self._episode_length}
        if self.recording:
            self._frames.append(self.env.render())
        return obs, reward, terminated, truncated, info

    def render(self) -> Any:
        return self.env.render()

    def close(self) -> None:
        if self.recording:
            self.stop_recording()
        self.env.close()

    def start_recording(self, video_name: str) -> None:
        """Record the frames of the episode that just started, to be written as `video_name`."""
        self.recording = True
        self._video_name = video_name
        self._frames = [self.env.render()]

    def stop_recording(self) -> None:
        """Write the recorded frames to the video."""
        # Imported here: moviepy is slow to import and only an env that records needs it.
        from moviepy.video.io.ImageSequenceClip import ImageSequenceClip

        self.video_folder.mkdir(parents=True, exist_ok=True)
        clip = ImageSequenceClip(self._frames, fps=self.metadata.get("render_fps", 30))
        clip.write_videofile(str(self.video_folder.joinpath(f"{self._video_name}.mp4")), logger=None)
        self._frames = []
        self.recording = False


class GymEnv(Env[ObsType, ActType]):
    """Play on a gymnasium environment, with whatever preprocessing it was built with (e.g. Atari's)."""

    env: gym.Env[ObsType, ActType]

    def __init__(self, env: gym.Env[ObsType, ActType], render_each_n_episodes: int | None) -> None:
        super().__init__(env, env.action_space, env.observation_space, render_each_n_episodes)

    def _reset(self, seed: int | None, options: dict[str, Any]) -> tuple[ObsType, dict[str, Any]]:
        return self.env.reset(seed=seed, options=options)

    def _step(self, action: ActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        return self.env.step(action)

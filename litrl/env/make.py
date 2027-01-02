from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, SupportsFloat, cast

import gymnasium as gym
from gymnasium.wrappers import FrameStackObservation, GrayscaleObservation, ResizeObservation
from loguru import logger

from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.algo.mcts.selection import UcbSelection
from litrl.common.agent import Agent, RandomMultiAgent
from litrl.env.connect_four import ConnectFour
from litrl.env.env import Env, GymEnv
from litrl.env.static_opponent import StaticOpponentEnv
from litrl.env.typing import GymId, PettingZooId, SingleAgentEnv
from litrl.env.unit_commitment import UnitCommitment
from litrl.schema.agent import OpponentAgent

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

    import numpy as np

    from litrl.schema.agent import OpponentSchema
    from litrl.schema.env import EnvSchema

ATARI_CONSOLE_FPS = 60
ATARI_FRAME_SKIP = 4  # console frames played per step, of which the last is rendered
ATARI_FIRE = 1
ATARI_EXTRA_MISSING = (
    "{env_id} needs ale-py, opencv and stable-baselines3, which are not all installed. "
    'Install them with: pip install "litrl[atari]"'
)


class FireOnLifeLossEnv(gym.Wrapper[Any, Any, Any, Any]):
    """Play FIRE as the step after each lost life: the game waits for it to serve the next ball."""

    def __init__(self, env: gym.Env[Any, Any]) -> None:
        super().__init__(env)
        self._life_lost = False

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        self._life_lost = False
        return self.env.reset(seed=seed, options=options)

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        ale = self.unwrapped.ale  # type: ignore[attr-defined]
        lives = ale.lives()
        step = self.env.step(ATARI_FIRE if self._life_lost else action)
        self._life_lost = ale.lives() < lives
        return step


class NoRewardTruncationEnv(gym.Wrapper[Any, Any, Any, Any]):
    """Truncate an episode at its `max_steps`-th step in a row without a reward."""

    def __init__(self, env: gym.Env[Any, Any], max_steps: int) -> None:
        super().__init__(env)
        self.max_steps = max_steps
        self._steps_without_reward = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        self._steps_without_reward = 0
        return self.env.reset(seed=seed, options=options)

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._steps_without_reward = 0 if float(reward) != 0 else self._steps_without_reward + 1
        return obs, reward, terminated, truncated or self._steps_without_reward >= self.max_steps, info


class TerminationRewardEnv(gym.Wrapper[Any, Any, Any, Any]):
    """Add `termination_reward` to the reward of a step that terminates its episode."""

    def __init__(self, env: gym.Env[Any, Any], termination_reward: float) -> None:
        super().__init__(env)
        self.termination_reward = termination_reward

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated:
            reward = float(reward) + self.termination_reward
        return obs, reward, terminated, truncated, info


class ResumableEmulator(gym.Wrapper[Any, Any, Any, Any]):
    """Give a pickle or a deep copy of an Atari env the emulator's state and the game's random stream.

    gymnasium pickles the game itself as a new one, built from its constructor's arguments.
    """

    def __getstate__(self) -> dict[str, Any]:
        game = self.unwrapped
        return {
            **self.__dict__,
            "emulator": game.ale.cloneState(include_rng=True),  # type: ignore[attr-defined]
            "np_random": game.np_random.bit_generator.state,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        emulator, np_random = state.pop("emulator"), state.pop("np_random")
        self.__dict__.update(state)
        self.unwrapped.ale.restoreState(emulator)  # type: ignore[attr-defined]
        self.unwrapped.np_random.bit_generator.state = np_random


class PicklableResizeObservation(ResizeObservation[Any]):
    """Pickle as the call that builds the wrapper: it holds a function that cannot be pickled."""

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.env, self.shape)


class PicklableGrayscaleObservation(GrayscaleObservation[Any]):
    """Pickle as the call that builds the wrapper: it holds a function that cannot be pickled."""

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.env,)


class ResumableEnv(gym.Wrapper[Any, Any, Any, Any]):
    """Bring a pickle or a deep copy of a Box2D env to the same point of its episode by playing the episode again.

    gymnasium pickles the env itself as a new one, built from its constructor's arguments, and Box2D gives no access
    to the whole state of its world. The physics are deterministic: the same actions from the same reset lead to the
    same state.
    """

    def __init__(self, env: gym.Env[Any, Any]) -> None:
        super().__init__(env)
        self._reset_seed: int | None
        self._reset_options: dict[str, Any] | None
        self._np_random_at_reset: Mapping[str, Any]
        self._episode_actions: list[Any]

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        self._reset_seed, self._reset_options = seed, options
        self._np_random_at_reset = self.env.np_random.bit_generator.state
        self._episode_actions = []
        return self.env.reset(seed=seed, options=options)

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        self._episode_actions.append(action)
        return self.env.step(action)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.env.np_random.bit_generator.state = self._np_random_at_reset
        self.env.reset(seed=self._reset_seed, options=self._reset_options)
        for action in self._episode_actions:
            self.env.step(action)


def import_atari_packages(env_id: GymId) -> tuple[ModuleType, ModuleType]:
    """Return `ale_py`, which holds the Atari environments, and stable-baselines3's wrappers for them.

    Both come with the `atari` extra, and stable-baselines3 takes seconds to import.
    """
    try:
        importlib.import_module("cv2")  # gymnasium's ResizeObservation resizes with opencv
        return (
            importlib.import_module("ale_py"),
            importlib.import_module("stable_baselines3.common.atari_wrappers"),
        )
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(ATARI_EXTRA_MISSING.format(env_id=env_id.value), name=error.name) from error


def make_multiagent(render_mode: str | None = None) -> ConnectFour:
    return ConnectFour(render_mode=render_mode)


def make(
    env_id: GymId | PettingZooId,
    *,
    val: bool = False,
    opponent: Agent[Any, Any] | None = None,
    max_steps_without_reward: int | None = None,
    life_loss_reward: float | None = None,
) -> Env[Any, Any]:
    logger.debug(f"Creating environment: {env_id.value}")
    render_mode = "rgb_array" if val else None
    env: gym.Env[Any, Any]
    match env_id:
        case PettingZooId.CONNECT_FOUR:
            return StaticOpponentEnv(
                make_multiagent(render_mode=render_mode),
                opponent,
            )
        case GymId.CARTPOLE:
            env = gym.make(id=env_id.value, render_mode=render_mode)
        case GymId.LUNAR_LANDER:
            env = ResumableEnv(gym.make(id=env_id.value, render_mode=render_mode))
        case GymId.BREAKOUT:
            ale_py, atari_wrappers = import_atari_packages(env_id)
            gym.register_envs(ale_py)
            env = ResumableEmulator(gym.make(env_id.value, render_mode=render_mode))
            env = atari_wrappers.NoopResetEnv(env, noop_max=30)
            env = atari_wrappers.MaxAndSkipEnv(env, skip=ATARI_FRAME_SKIP)
            if max_steps_without_reward is not None:
                # Inside the wrapper that ends training episodes at a lost life, which then starts a new game.
                env = NoRewardTruncationEnv(env, max_steps_without_reward)
            # Training ends an episode at each lost life and clips the rewards to their sign;
            # validation plays whole games and scores them in the game's points.
            env = FireOnLifeLossEnv(env) if val else atari_wrappers.EpisodicLifeEnv(env)
            if "FIRE" in env.unwrapped.get_action_meanings():  # type: ignore[union-attr]
                env = atari_wrappers.FireResetEnv(env)
            if not val:
                env = atari_wrappers.ClipRewardEnv(env)
                if life_loss_reward is not None:
                    # A training episode is one life, so the step that terminates it is the one that loses the life.
                    env = TerminationRewardEnv(env, life_loss_reward)
            env = PicklableResizeObservation(env, (84, 84))
            env = PicklableGrayscaleObservation(env)
            env = FrameStackObservation(env, stack_size=4)
            env.metadata = {**env.metadata, "render_fps": ATARI_CONSOLE_FPS // ATARI_FRAME_SKIP}
        case GymId.UNIT_COMMITMENT:
            env = UnitCommitment.from_config(render_mode)
    return GymEnv(env)


def make_opponent(cfg: OpponentSchema, np_random: np.random.Generator) -> Agent[Any, Any]:
    """Build the opponent of the config; its moves or its rollouts draw from `np_random`."""
    match cfg.agent:
        case OpponentAgent.RANDOM:
            return RandomMultiAgent(np_random)
        case OpponentAgent.MCTS:
            return MCTSAgent(
                MCTSConfig(
                    simulations=cfg.simulations,
                    evaluation_strategy=VanillaRollout(RandomMultiAgent(np_random)),
                    selection=UcbSelection(exploration_coef=cfg.exploration),
                ),
            )


def make_env(cfg: EnvSchema, *, val: bool, opponent_np_random: np.random.Generator) -> SingleAgentEnv[Any, Any]:
    """Create the env to train on, or the one to validate on."""
    opponent = cfg.val_opponent if val else cfg.opponent
    env = make(
        cfg.id,
        val=val,
        opponent=None if opponent is None else make_opponent(opponent, opponent_np_random),
        max_steps_without_reward=cfg.max_steps_without_reward,
        life_loss_reward=cfg.life_loss_reward,
    )
    return cast(SingleAgentEnv[Any, Any], env)

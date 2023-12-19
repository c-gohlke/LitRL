from typing import Generic, TypeVar

import numpy as np
from gymnasium.spaces import Space
from pettingzoo.utils.env import AECEnv
from pettingzoo.utils.wrappers import BaseWrapper

from lightning_rl.common.opponent import Opponent, RandomOpponent

OpponentType = TypeVar("OpponentType", bound=Opponent)


class OpponentWrapper(BaseWrapper, Generic[OpponentType]):
    """Used to use MultiAgent environments (e.g. connect4) with the same API as farama's gym."""

    def __init__(self, env: AECEnv, opponent: OpponentType | None = None):
        super().__init__(env)
        self.opponent = opponent or RandomOpponent()
        self.agent_started: bool
        self.np_random: np.random.Generator

    @property
    def opponent_name(self) -> str:
        return "player_1" if self.agent_started else "player_0"

    @property
    def agent_name(self) -> str:
        return "player_0" if self.agent_started else "player_1"

    @property
    def action_space(self) -> Space:
        return self.env.action_space(self.agent_name)

    @property
    def observation_space(self) -> Space:
        return self.env.observation_space(self.agent_name)["observation"]

    def step(self, action):
        super().step(action)
        terminated = self.terminations[self.agent_name]
        truncated = self.truncations[self.agent_name]
        if not (terminated or truncated):
            self.opponent_step()
            terminated = terminated or self.terminations[self.opponent_name]
            truncated = truncated or self.truncations[self.opponent_name]
        info = self.infos[self.agent_selection]
        observation = self.observe(self.agent_name)
        info["action_mask"] = observation["action_mask"]
        return (
            observation["observation"],
            self._cumulative_rewards[self.agent_name],
            terminated,
            truncated,
            info,
        )

    def opponent_step(self):
        action = self.opponent.get_action(self.env)
        super().step(action)
        if self.render_mode is not None:
            self.render()

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed, options)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.agent_started = self.np_random.choice([True, False])
        if not self.agent_started:
            self.opponent_step()
        observation = self.observe(self.agent_name)
        return observation["observation"], {"action_mask": observation["action_mask"]}

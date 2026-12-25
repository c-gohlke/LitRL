from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from litrl.common.agent import Agent
from litrl.common.observation import process_obs
from litrl.env.typing import MultiAgentEnv
from litrl.model.sac.model import ActionType as SacActionType
from litrl.model.sac.model import Actor

SacMultiAgentEnv = MultiAgentEnv[Any, SacActionType, Any]


class SacMultiAgent(Agent[SacMultiAgentEnv, SacActionType], ABC):
    def __init__(self, actor: Actor) -> None:
        super().__init__()
        self._actor = actor

    def update(self, actor: Actor) -> None:
        self._actor = actor

    @abstractmethod
    def get_action(self, env: SacMultiAgentEnv) -> SacActionType:
        raise NotImplementedError


class SacStochasticAgent(SacMultiAgent):
    def get_action(self, env: SacMultiAgentEnv) -> SacActionType:
        obs = env.observe(env.unwrapped.agent_selection)
        device = next(self._actor.parameters()).device  # a self-play opponent is a copy of the actor being trained
        return np.int64(
            self._actor.get_action(
                process_obs(obs["observation"], device),
                obs["action_mask"],
            ),
        )


class SacDeterministicAgent(SacMultiAgent):
    def get_action(self, env: SacMultiAgentEnv) -> SacActionType:
        obs = env.observe(env.unwrapped.agent_selection)
        device = next(self._actor.parameters()).device
        return np.int64(
            self._actor.greedy_action(
                process_obs(obs["observation"], device),
                obs["action_mask"],
            ),
        )

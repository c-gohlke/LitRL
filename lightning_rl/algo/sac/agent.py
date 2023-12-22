from abc import ABC, abstractmethod

from pettingzoo.utils.env import AECEnv

from lightning_rl.algo.sac.model import Actor
from lightning_rl.common.agent import Agent
from lightning_rl.common.observation import process_obs


class SacAgent(Agent, ABC):
    def __init__(self, actor: Actor):
        super().__init__()
        self._actor = actor

    def update(self, actor: Actor) -> None:
        self._actor = actor

    @abstractmethod
    def get_action(self, env: AECEnv) -> int:
        raise NotImplementedError


class SacStochasticAgent(SacAgent):
    def get_action(self, env: AECEnv) -> int:
        obs = env.observe(env.agent_selection)
        return self._actor.get_action(
            process_obs(obs["observation"]),
            obs["action_mask"],
        )

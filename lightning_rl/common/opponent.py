from abc import ABC, abstractmethod

from pettingzoo.utils.env import AECEnv


class Opponent(ABC):
    @abstractmethod
    def get_action(self, env: AECEnv) -> int:
        raise NotImplementedError


class RandomOpponent(Opponent):
    def get_action(self, env: AECEnv):
        obs = env.observe(env.agent_selection)
        return env.action_space(env.agent_selection).sample(obs["action_mask"])

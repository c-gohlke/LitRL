import torch
from gymnasium import ObservationWrapper


class TorchWrapper(ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = env.observation_space

    def observation(self, observation):
        return torch.tensor(observation.flatten(), dtype=torch.float32).unsqueeze(0)

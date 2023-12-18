from gymnasium import Env
from loguru import logger
import numpy.typing as npt
from gymnasium.spaces import Space
from pettingzoo.utils.env import AECEnv
from pettingzoo.utils.wrappers import BaseWrapper
import onnxruntime
from pathlib import Path
import numpy as np
from scipy.special import softmax
from abc import ABC, abstractmethod
from huggingface_hub import hf_hub_download

ILLEGAL_LOGIT = -1e5

class Opponent(ABC):
    @abstractmethod
    def get_action(self, env: AECEnv) -> int:
        raise NotImplementedError

class SACActor(Opponent):
    def __init__(self, path: Path | None = None):
        if path is None:
            repo_id = "c-gohlke/connect4SAC"
            logger.debug(f"Downloading opponent from huggingface repo {repo_id}")
            path = Path(hf_hub_download(repo_id=repo_id, filename="model.onnx"))
        self.update(path)
        
    def get_logits(self, env: AECEnv) -> npt.NDArray:
        obs = env.observe(env.agent_selection)
        processed_obs = np.expand_dims(obs["observation"].flatten(), axis=0).astype(
            np.float32
        )
        onnx_inputs = {self.input_name: processed_obs}
        logits = np.array(self.onnx_model.run(None, onnx_inputs)).flatten()
        logits[~obs["action_mask"].astype(bool)] = ILLEGAL_LOGIT
        return logits
    
    def update(self, path: Path)->None:
        self.onnx_model = onnxruntime.InferenceSession(path)
        self.input_name = self.onnx_model.get_inputs()[0].name
        
class StochasticActor(SACActor):
    def __init__(self, seed: int | None = None):
        super().__init__()
        self.np_random = np.random.default_rng(seed=seed)
        
    def get_action(self, env)->int:
        logits = self.get_logits(env)
        probs = softmax(logits)
        return self.np_random.choice(len(probs), p=probs)

class RandomActor(Opponent):
    def get_action(self, env: Env):
        obs = env.observe(env.agent_selection)
        return env.action_space(env.agent_selection).sample(obs["action_mask"])

class OpponentWrapper(BaseWrapper):
    """Used to use MultiAgent environments (e.g. connect4) with the same API as farama's gym."""
    def __init__(self, env: AECEnv, opponent: Opponent | None=None):
        super().__init__(env)
        self.opponent = opponent or RandomActor()

    @property
    def action_space(self, player: str = "player_1") -> Space:
        return self.env.action_space(player)

    @property
    def observation_space(self) -> Space:
        return self.env.observation_space("player_1")["observation"]

    def step(self, action):
        super().step(action)
        terminated = self.terminations["player_1"]
        truncated = self.truncations["player_1"]
        if not (terminated or truncated):
            self.opponent_step()
            terminated = terminated or self.terminations["player_0"]
            truncated = truncated or self.truncations["player_0"]
        info = self.infos[self.agent_selection]
        observation = self.observe("player_1")
        info["action_mask"] = observation["action_mask"]
        return (
            observation["observation"],
            self._cumulative_rewards["player_1"],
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
        self.opponent_step()
        observation = self.observe("player_1")
        return observation["observation"], {"action_mask": observation["action_mask"]}

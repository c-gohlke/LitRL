from abc import ABC, abstractmethod
import onnxruntime
import scipy
from pettingzoo.utils.env import AECEnv
from pathlib import Path
from lightning_rl.algo.sac.model import Actor
from lightning_rl.common.agent import Agent
from lightning_rl.common.observation import process_obs
from huggingface_hub import hf_hub_download
from loguru import logger
import numpy as np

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

class OnnxSacAgent(SacAgent, ABC):
    def __init__(self, onnx_path: Path|None=None)->None:
        if onnx_path is None:
            onnx_path = Path(hf_hub_download(repo_id="c-gohlke/connect4SAC", filename="model.onnx"))
        self.onnx_model = onnxruntime.InferenceSession(onnx_path)
        
    def get_logits(self, env: AECEnv) -> np.ndarray:
        obs = env.observe(env.agent_selection)
        processed_obs = np.expand_dims(obs["observation"].flatten(), axis=0).astype(
            np.float32
        )
        onnx_inputs = {self.onnx_model.get_inputs()[0].name: processed_obs}
        logits = np.array(self.onnx_model.run(None, onnx_inputs)).flatten()
        logits[~obs["action_mask"].astype(bool)] = -1e5
        logger.debug(f"onnx logits are {logits}")
        return logits
        
    @abstractmethod
    def get_action(self, env: AECEnv) -> int:
        raise NotImplementedError

class OnnxSacDeterministicAgent(OnnxSacAgent):        
    def get_action(self, env: AECEnv) -> int:
        logits = self.get_logits(env)
        action = np.argmax(logits)
        logger.info(f"Bot plays {action}")
        return action
    
class OnnxSacStochasticAgent(OnnxSacAgent):        
    def get_action(self, env: AECEnv) -> int:
        logits = self.get_logits(env)
        probs = scipy.special.softmax(logits, axis=-1)
        action = np.random.choice(len(probs), p=probs)
        logger.info(f"Bot plays {action}")
        return action
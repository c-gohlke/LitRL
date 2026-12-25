from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime
import scipy
import yaml
from huggingface_hub import hf_hub_download

from litrl.common.agent import Agent
from litrl.common.huggingface import DEFAULT_MODEL_REPO
from litrl.common.observation import process_obs
from litrl.env.typing import MultiAgentEnv
from litrl.model.sac.model import ActionType as SacActionType
from litrl.model.sac.model import Actor

SacMultiAgentEnv = MultiAgentEnv[Any, SacActionType, Any]

CONNECT_FOUR_MASAC_DIR = "models/ConnectFour-v3/MaSac"


def download_best_connect_four_policy() -> Path:
    """Fetch the best published Connect Four policy from the model repository."""
    repo_id = os.environ.get("HF_MODEL_REPO", DEFAULT_MODEL_REPO)
    results_path = hf_hub_download(repo_id=repo_id, filename=f"{CONNECT_FOUR_MASAC_DIR}/results.yaml")
    with Path(results_path).open() as file:
        results: dict[str, float] = yaml.safe_load(file)
    best_run_id = max(results, key=lambda run_id: results[run_id])
    return Path(hf_hub_download(repo_id=repo_id, filename=f"{CONNECT_FOUR_MASAC_DIR}/{best_run_id}/model.onnx"))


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


class OnnxSacMultiAgent(Agent[SacMultiAgentEnv, SacActionType], ABC):
    """Play with an exported SAC policy.

    Not a `SacMultiAgent`: it holds an ONNX session rather than a torch actor that could be swapped.
    """

    def __init__(self, onnx_path: Path | None = None, np_random: np.random.Generator | None = None) -> None:
        super().__init__(np_random)
        if onnx_path is None:
            onnx_path = download_best_connect_four_policy()
        self.onnx_model = onnxruntime.InferenceSession(onnx_path)

    def get_logits(self, env: SacMultiAgentEnv) -> npt.NDArray[np.float64]:
        obs = env.observe(env.unwrapped.agent_selection)
        processed_obs = np.expand_dims(obs["observation"].flatten(), axis=0).astype(
            np.float32,
        )
        onnx_inputs = {self.onnx_model.get_inputs()[0].name: processed_obs}
        logits = np.array(self.onnx_model.run(None, onnx_inputs)).flatten()
        logits[~obs["action_mask"].astype(bool)] = -1e5
        return logits

    @abstractmethod
    def get_action(self, env: SacMultiAgentEnv) -> SacActionType:
        raise NotImplementedError


class OnnxSacDeterministicMultiAgent(OnnxSacMultiAgent):
    def get_action(self, env: SacMultiAgentEnv) -> SacActionType:
        logits = self.get_logits(env)
        return np.argmax(logits)


class OnnxSacStochasticMultiAgent(OnnxSacMultiAgent):
    def get_action(self, env: SacMultiAgentEnv) -> SacActionType:
        logits = self.get_logits(env)
        probabilities = scipy.special.softmax(logits, axis=-1)
        action = self._np_random.choice(len(probabilities), p=probabilities)
        return np.int64(action)

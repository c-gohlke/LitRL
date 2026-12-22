from pathlib import Path

import numpy as np
import pytest
import torch

from litrl.env.connect_four import ConnectFour
from litrl.model.sac.multi_agent import OnnxSacDeterministicMultiAgent, OnnxSacStochasticMultiAgent
from tests.fixtures.env.connect_four import ConnectFourFixtures

OBS_SIZE = 6 * 7 * 2
N_ACTIONS = 7
PREFERRED_ACTION = 5


class TestOnnxSacAgent(ConnectFourFixtures):
    @pytest.fixture()
    def onnx_path(self, tmp_path: Path) -> Path:
        """Export a policy whose logits strongly favour one action, whatever the observation."""
        policy = torch.nn.Linear(OBS_SIZE, N_ACTIONS)
        with torch.no_grad():
            policy.weight.zero_()
            policy.bias.zero_()
            policy.bias[PREFERRED_ACTION] = 20
        path = tmp_path.joinpath("model.onnx")
        torch.onnx.export(
            policy, (torch.zeros(1, OBS_SIZE),), str(path), input_names=["input"], output_names=["output"]
        )
        return path

    def test_deterministic_agent(self, onnx_path: Path, connect_four: ConnectFour) -> None:
        agent = OnnxSacDeterministicMultiAgent(onnx_path)
        assert agent.get_action(connect_four) == PREFERRED_ACTION

    def test_stochastic_agent(self, onnx_path: Path, connect_four: ConnectFour) -> None:
        agent = OnnxSacStochasticMultiAgent(onnx_path)
        assert {int(agent.get_action(connect_four)) for _ in range(20)} == {PREFERRED_ACTION}

    def test_stochastic_agent_is_seedable(self, onnx_path: Path, connect_four: ConnectFour) -> None:
        agent = OnnxSacStochasticMultiAgent(onnx_path, np_random=np.random.default_rng(seed=1))
        agent.seed(1)
        assert agent.get_action(connect_four) == PREFERRED_ACTION

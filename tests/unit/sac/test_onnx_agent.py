from pathlib import Path

import numpy as np
import pytest
import torch

from litrl.env.connect_four import ConnectFour
from litrl.model.sac import multi_agent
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

    def test_default_policy_is_the_best_published_run(
        self, onnx_path: Path, connect_four: ConnectFour, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a path, the agent plays the best run listed in the model repository."""
        results_path = tmp_path.joinpath("results.yaml")
        results_path.write_text("worse-run: 0.5\nbest-run: 1.0\n")
        files = {
            "models/ConnectFour-v3/MaSac/results.yaml": results_path,
            "models/ConnectFour-v3/MaSac/best-run/model.onnx": onnx_path,
        }
        requested_repos = []

        def fake_download(repo_id: str, filename: str) -> str:
            requested_repos.append(repo_id)
            return str(files[filename])

        monkeypatch.setattr(multi_agent, "hf_hub_download", fake_download)
        monkeypatch.setenv("HF_MODEL_REPO", "someone/models")

        agent = OnnxSacDeterministicMultiAgent()

        assert agent.get_action(connect_four) == PREFERRED_ACTION
        assert set(requested_repos) == {"someone/models"}

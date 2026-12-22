---
license: mit
library_name: litrl
pipeline_tag: reinforcement-learning
tags:
- reinforcement-learning
- onnx
- pytorch
- pytorch-lightning
- torchrl
- CartPole-v1
- LunarLander-v2
- connect-four
---

# LitRL models

Agents trained with [LitRL](https://pypi.org/project/litrl/), an implementation of reinforcement learning
algorithms in PyTorch Lightning. Every training run that uploads its result adds a folder to this repository.

Play against the Connect Four agents in the [demo](https://c-gohlke-litrl-demo-frontend.hf.space/folder/ConnectFour).

## Models

| Environment    | Algorithm | Model file   |
| -------------- | --------- | ------------ |
| CartPole-v1    | Sac       | `model.onnx` |
| LunarLander-v2 | Sac       | `model.onnx` |
| ConnectFour-v3 | MaSac     | `model.onnx` |
| ConnectFour-v3 | AlphaGo   | `model.pt`   |

## Layout

```text
models/<environment>/results.yaml                  best score of each algorithm
models/<environment>/<algorithm>/results.yaml      best score of each run
models/<environment>/<algorithm>/<run id>/         one training run
```

A run folder holds the model file, the configuration it was trained with and, for most runs, a recording of
the agent (`demo.gif`, `demo.mp4`) and the MLflow logs (`mlruns/`).

## Usage

Download the best CartPole model:

```python
import yaml
from huggingface_hub import hf_hub_download

REPO = "c-gohlke/LitRL"
ENV = "CartPole-v1"


def load_yaml(path_in_repo: str) -> dict[str, float]:
    with open(hf_hub_download(REPO, path_in_repo)) as file:
        return yaml.safe_load(file)


env_results = load_yaml(f"models/{ENV}/results.yaml")
algorithm = max(env_results, key=env_results.get)
run_results = load_yaml(f"models/{ENV}/{algorithm}/results.yaml")
run_id = max(run_results, key=run_results.get)
model_path = hf_hub_download(REPO, f"models/{ENV}/{algorithm}/{run_id}/model.onnx")
```

Train and upload your own with `pip install "litrl[torchrl]"`.

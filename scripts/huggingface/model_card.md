---
license: mit
library_name: litrl
pipeline_tag: reinforcement-learning
tags:
- reinforcement-learning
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

| Environment    | Algorithm |
| -------------- | --------- |
| CartPole-v1    | Sac       |
| LunarLander-v2 | Sac       |
| ConnectFour-v3 | MaSac     |
| ConnectFour-v3 | AlphaGo   |

## Layout

```text
models/<environment>/results.yaml                  best score of each algorithm
models/<environment>/<algorithm>/results.yaml      best score of each run
models/<environment>/<algorithm>/<run id>/         one training run
```

A run folder holds the checkpoint (`model.pt`), the configuration it was trained with and, for most runs, a recording of
the agent (`demo.gif`, `demo.mp4`) and the MLflow logs (`mlruns/`).

## Usage

Load the best CartPole model:

```python
from litrl.common.load import best_run_id, load
from litrl.env.typing import GymId
from litrl.model.typing import ModelId

model = load(GymId.CARTPOLE, ModelId.SAC, best_run_id(GymId.CARTPOLE, ModelId.SAC))
```

Train and upload your own with `pip install "litrl[torchrl]"`.

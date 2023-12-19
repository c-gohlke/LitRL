# Lightning RL

Implementation of Reinforcement Learning algorithms using Lighting, torchrl and mlflow.

This code was largely influenced by the implementations in [CleanRL](https://github.com/vwxyzjn/cleanrl/tree/master) and [Lizhi](https://github.com/Lizhi-sjtu/DRL-code-pytorch).

The SAC implementation was also influenced by [Haarnooja SAC](https://github.com/haarnoja/sac), the Online Decision Transformer implementation was influenced by [ODT](https://github.com/facebookresearch/online-dt)

## Get Started

:exclamation: Some of the dependencies don't support python 3.12 yet

Ensure you're using python3.11:

```bash
python -V
```

If not, create a new environment:

```bash
conda create -n python3.11.6 python=3.11.6
conda activate python3.11.6
```

Create a .env file and edit information (optional, needed for Huggingface integration)

```bash
cp .env.example .env
```

```bash
# build a new python virtual environment
make .venv
source .venv/bin/activate
bash scripts/train/sac_connect4.sh
```

## TODO

pypi

Implement Rainbow, ODT

work with tensorclass, not tensordict

add unit tests

Rust MCTS

to_huggingface

from __future__ import annotations
from torch import nn
from pathlib import Path
import pickle
from typing import TYPE_CHECKING
import os
from lightning.pytorch.utilities.types import STEP_OUTPUT, OptimizerLRScheduler
import torch
from lightning import LightningModule
from litrl.common.huggingface import DATASET_REPO_TYPE
from tensordict import tensorclass
from huggingface_hub import hf_hub_download

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

@tensorclass
class Experience:
    obs: torch.Tensor
    mask: torch.Tensor
    action: torch.Tensor
    visits: torch.Tensor
    root_values: torch.Tensor
    next_obs: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor

class AlphaGo(LightningModule):
    def __init__(
        self, obs_shape: int = 84, n_actions: int = 7, hidden_size: int = 64
    ) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_shape, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions),
            nn.Softmax(dim=-1),
        )
        self.criterion = torch.nn.CrossEntropyLoss()

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return torch.optim.Adam(self.actor.parameters())

    def training_step(self, batch: Experience, _: int) -> STEP_OUTPUT:
        out = self.actor(batch.obs.float())
        loss = self.criterion(out, batch.visits)
        self.log("loss", loss, prog_bar=True)
        return loss

    def train_dataloader(self) -> DataLoader[Experience]:
        path = hf_hub_download(
            repo_id=os.environ["HF_DATASET_REPO"],
            repo_type=DATASET_REPO_TYPE,
            filename="mcts/buffer.pickle",
        )
        with Path(path).open("rb") as f:
            return pickle.load(f)

if __name__ == "__main__":
    from lightning import Trainer
    trainer = Trainer()
    model = AlphaGo()
    trainer.fit(model)

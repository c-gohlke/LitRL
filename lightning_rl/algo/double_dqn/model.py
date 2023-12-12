from copy import deepcopy
from typing import Any

import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT
from loguru import logger

from lightning_rl.algo.dqn.config_schema import ModelConfigSchema
from lightning_rl.algo.dqn.model import DQN


class DoubleDQN(DQN):
    def __init__(self, cfg: ModelConfigSchema) -> None:
        logger.info(cfg)
        super().__init__(cfg)

    def build_network(self) -> torch.nn.Sequential:
        super().build_network()
        self.target_net = deepcopy(self.net)

    def training_step(self, batch, _):
        self.acquire_experience()

        with torch.no_grad():
            next_q_values = self.target_net(batch["next_obs"])
            next_values = torch.max(next_q_values, dim=-1).values
        td_target = (1 - batch["terminated"]) * next_values

        current_q_values = self.net(batch["obs"])
        current_values = torch.max(current_q_values, dim=-1).values
        pred = current_values + self.cfg.gamma * batch["reward"]
        loss = self.criterion(pred, td_target)
        self.log("loss", loss, prog_bar=True)
        return {"loss": loss}

    def on_train_batch_end(
        self, outputs: STEP_OUTPUT, batch: Any, batch_idx: int
    ) -> None:
        super().on_train_batch_end(outputs, batch, batch_idx)
        if batch_idx % 500 == 0:
            self.target_net = deepcopy(self.net)

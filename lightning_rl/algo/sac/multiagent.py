from copy import deepcopy
from typing import Any

from lightning.pytorch.utilities.types import STEP_OUTPUT
from loguru import logger

from lightning_rl.common.schema import ModelConfigSchema
from lightning_rl.wrappers import OpponentWrapper

from .model import SAC


class MultiagentConfigSchema(ModelConfigSchema):
    update_opponent_score: float


class MASAC(SAC[OpponentWrapper, MultiagentConfigSchema]):
    def __init__(self, cfg: MultiagentConfigSchema):
        super().__init__(cfg)
        self.env.opponent = deepcopy(self.actor)

    def on_validation_batch_end(
        self, outputs: STEP_OUTPUT, batch: Any, batch_idx: int, dataloader_idx: int = 0,
    ) -> None:
        super().on_validation_batch_end(outputs, batch, batch_idx, dataloader_idx)
        score = self.val_metric.compute()
        if score > self.cfg.update_opponent_score and self.val_metric._num_vals_seen >= self.val_metric.window:
            logger.debug(
                f"Running mean {score} > {self.cfg.update_opponent_score}, updating opponent",
            )
            self.env.opponent = deepcopy(self.actor)
            self.val_metric.reset()
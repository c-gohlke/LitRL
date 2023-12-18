from pathlib import Path
from typing import Any
from lightning.pytorch.utilities.types import STEP_OUTPUT
from .model import SAC
from loguru import logger
from lightning_rl.wrappers import OpponentWrapper
from lightning_rl.common.schema import ModelConfigSchema

class MultiagentConfigSchema(ModelConfigSchema):
    update_opponent_score: float

class MASAC(SAC[OpponentWrapper, MultiagentConfigSchema]):
    def __init__(self, cfg: MultiagentConfigSchema):
        super().__init__(cfg)
    
    def on_validation_batch_end(self, outputs: STEP_OUTPUT, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None:
        super().on_validation_batch_end(outputs, batch, batch_idx, dataloader_idx)
        score = self.val_metric.compute()
        if score > self.cfg.update_opponent_score:
            logger.debug(f"Running mean {score} > {self.cfg.update_opponent_score}, updating opponent")
            new_path = Path(f"temp/{self.global_step}.onnx")
            self.export(new_path)
            self.env.opponent.update(new_path)
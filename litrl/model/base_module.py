from abc import ABC
from typing import TYPE_CHECKING, Any, Generic

from lightning import LightningModule
from lightning.pytorch.loggers import MLFlowLogger

from litrl.schema.model import ModelConfigSchemaType

if TYPE_CHECKING:
    import torch
    from torchrl.data.replay_buffers.replay_buffers import TensorDictReplayBuffer

    from litrl.env.env import Env
    from litrl.schema.env import EnvSchema


class LitRLModule(LightningModule, ABC, Generic[ModelConfigSchemaType]):
    default_config: "ModelConfigSchemaType"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.buffer: "TensorDictReplayBuffer"
        self.obs: "torch.Tensor"
        self.cfg: "ModelConfigSchemaType"
        self.env_cfg: "EnvSchema"

    def on_validation_epoch_end(self) -> None:
        """Log the epoch's validation videos to the MLflow run."""
        super().on_validation_epoch_end()
        if self.trainer.sanity_checking or not isinstance(self.logger, MLFlowLogger):
            return
        val_env: Env[Any, Any] = self.val_env  # type: ignore[assignment]  # each model builds its own
        if val_env.recording:
            # The last episode's video is otherwise only written at the next reset.
            val_env.stop_recording()
        for video in sorted(val_env.video_folder.glob(f"*-epoch-{self.current_epoch}.mp4")):
            self.logger.experiment.log_artifact(self.logger.run_id, str(video), artifact_path="videos")

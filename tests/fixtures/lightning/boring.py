from typing import Any

import torch
from lightning.pytorch.demos.boring_classes import BoringModel
from lightning.pytorch.utilities.types import STEP_OUTPUT
from tensordict import TensorDict
from torchrl.data import LazyMemmapStorage, TensorDictReplayBuffer

from litrl.schema.env import EnvSchema
from litrl.schema.model import BufferSchema, ModelConfigSchema, NetworkType


class BoringValRewardLoggingActor(BoringModel):
    default_config = ModelConfigSchema[Any](
        seed=123,
        lr=0.001,
        gamma=0.99,
        n_hidden_layers=2,
        hidden_size=32,
        warm_start_steps=0,
        tau=0.01,
        epsilon=0,
        buffer=BufferSchema(
            batch_size=2,
            max_size=2,
        ),
        target_entropy_scale=0,
        network=NetworkType.MLP,
        val_episodes=1,
        env_id="CartPole-v1",
        env_fabric=EnvSchema(id="CartPole-v1", _target_="litrl.make"),
        val_env_fabric=EnvSchema(id="CartPole-v1", _target_="litrl.make"),
    )

    def __init__(self, cfg: ModelConfigSchema[Any] = default_config) -> None:
        super().__init__()
        self.cfg = cfg
        self.obs = torch.empty((32,))
        self.buffer = TensorDictReplayBuffer(
            storage=LazyMemmapStorage(max_size=10),
            batch_size=2,
        )
        td = TensorDict({"obs": torch.empty((1, 32))}, batch_size=1)
        self.buffer.add(td)

    def validation_step(self, batch: Any, batch_idx: int) -> STEP_OUTPUT:
        self.log("val_reward", float(self.current_epoch))
        return super().validation_step(batch, batch_idx)

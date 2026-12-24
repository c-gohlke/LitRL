from __future__ import annotations

import os
import pickle  # nosec B403
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Generator, List, Optional, cast

import numpy as np
import numpy.typing as npt
import requests
import torch
from gymnasium.spaces import Box, Discrete
from huggingface_hub import hf_hub_download
from loguru import logger
from torchrl.data import LazyMemmapStorage
from torchrl.data.replay_buffers.replay_buffers import TensorDictReplayBuffer

from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfigBuilder
from litrl.common.agent import Agent, RandomMultiAgent
from litrl.common.dummy_loader import DummyLoader
from litrl.common.huggingface import DATASET_REPO_TYPE
from litrl.env.typing import SingleAgentEnv
from litrl.model.alphago.actor import Actor
from litrl.model.alphago.critic import Critic
from litrl.model.alphago.experience import Experience
from litrl.model.alphago.gen_dataset import gen_dataset
from litrl.model.base_module import LitRLModule
from litrl.schema.model import ModelConfigSchema

if TYPE_CHECKING:
    from lightning.pytorch.utilities.types import OptimizerLRScheduler
    from tensordict import TensorDictBase
    from torch.utils.data import DataLoader

ObsType = npt.NDArray[np.float64]
Mask = Optional[npt.NDArray[np.int8]]
ProcessedObsType = torch.Tensor
ActionType = np.int64
InfoType = Dict[str, Any]
EnvType = SingleAgentEnv[Any, Any]


class AlphaGo(LitRLModule[ModelConfigSchema[EnvType]]):
    def __init__(
        self,
        cfg: ModelConfigSchema[EnvType],
    ) -> None:
        self.save_hyperparameters()
        super().__init__()
        self.automatic_optimization = False
        self.cfg = cfg
        self.env = cfg.env_fabric.instantiate()
        self.env.reset(seed=self.cfg.seed)
        self.val_env = cfg.val_env_fabric.instantiate()
        self.val_env.reset(seed=self.cfg.seed + 1)

        self.actor_criterion = torch.nn.CrossEntropyLoss()
        self.critic_criterion = torch.nn.MSELoss()
        self.opponents: dict[str, Agent[Any, int]] = {
            f"mcts_{simulations}": MCTSAgent(MCTSConfigBuilder().set_simulations(simulations).build())
            for simulations in [10]  # , 25, 50, 100, 250, 500]
        }
        self.opponents["random"] = RandomMultiAgent()
        action_space = self.val_env.action_space
        obs_space = self.val_env.observation_space
        if not isinstance(action_space, Discrete):
            raise TypeError(action_space, "env action_space is not Discrete")
        if not isinstance(obs_space, Box):
            msg = f"{obs_space} env observation space is not a Box"
            raise TypeError(
                msg,
            )
        n_actions = int(action_space.n)
        obs_shape = obs_space.shape
        obs_size = 1
        for s in obs_shape:
            obs_size *= s
        self.actor = Actor(obs_size, self.cfg.hidden_size, n_actions, self.cfg.n_hidden_layers)
        self.critic = Critic(obs_size, self.cfg.hidden_size, self.cfg.n_hidden_layers)

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return (
            torch.optim.Adam(self.actor.parameters(), lr=self.cfg.lr),
            torch.optim.Adam(self.critic.parameters(), lr=self.cfg.lr),
        )

    def training_step(self, tensordict: TensorDictBase, _: int) -> None:
        # The buffer stores plain tensordicts: torchrl can neither sample nor checkpoint tensorclass storage.
        batch = Experience.from_tensordict(tensordict.exclude("index"))  # type: ignore[attr-defined]
        actor_optimizer, critic_optimizer = cast(List[torch.optim.Optimizer], self.optimizers())
        predicted_distribution = self.actor(batch.obs.squeeze(1).float())
        target_distribution = batch.visits.squeeze(1)
        actor_loss: torch.Tensor = self.actor_criterion(
            predicted_distribution,
            target_distribution,
        )
        self.log("actor_loss", value=actor_loss, prog_bar=True)
        actor_optimizer.zero_grad()
        self.manual_backward(actor_loss)
        actor_optimizer.step()

        predicted_winrate = self.critic(batch.obs.squeeze(1).float())
        critic_loss: torch.Tensor = self.critic_criterion(
            predicted_winrate,
            batch.root_value.float(),
        )
        self.log("critic_loss", value=critic_loss, prog_bar=True)
        critic_optimizer.zero_grad()
        self.manual_backward(critic_loss)
        critic_optimizer.step()

    def train_dataloader(self) -> DataLoader[Experience]:
        experience = self._published_experience()
        if experience is None:
            experience = gen_dataset(buffer_size=self.cfg.warm_start_steps or 10_000)

        buffer = TensorDictReplayBuffer(
            storage=LazyMemmapStorage(max_size=self.cfg.buffer.max_size),
            batch_size=self.cfg.buffer.batch_size,
        )
        buffer.extend(experience.to_tensordict())  # type: ignore[attr-defined]
        return buffer  # type: ignore[no-any-return]

    @staticmethod
    def _published_experience() -> Experience | None:
        """Fetch the MCTS dataset from the huggingface dataset repository, if there is one to read."""
        repo_id = os.environ.get("HF_DATASET_REPO")
        if not repo_id:
            logger.warning("HF_DATASET_REPO is not set, generating a new MCTS dataset")
            return None
        try:
            path = hf_hub_download(
                repo_id=repo_id,
                repo_type=DATASET_REPO_TYPE,
                filename="mcts_experience/c3c5b1d8-7c10-4aa8-94c1-64374acf1f21/experience.pt",
            )
        except requests.exceptions.HTTPError:
            return None
        try:
            with Path(path).open("rb") as f:
                # The dataset is a pickled tensorclass from our own HF dataset repo, not a plain state dict.
                experience: Experience = torch.load(f, weights_only=False)  # nosec B614
        except (AttributeError, pickle.UnpicklingError, RuntimeError):
            # Datasets pickled with tensordict 0.2 cannot be read by current tensordict releases.
            logger.warning("Stored MCTS dataset is not readable with this tensordict version, generating a new one")
            return None
        return experience

    def val_dataloader(self) -> DataLoader[Generator[None, None, None]]:
        """Return a dummy dataset that will be ignored."""
        return DummyLoader()

    @staticmethod
    def process_obs(obs: ObsType) -> ProcessedObsType:
        return torch.tensor(obs.flatten(), dtype=torch.float32).unsqueeze(0)

    @torch.no_grad()
    def validation_step(self, batch: Any) -> None:
        """Play against benchmark static opponent."""
        del batch
        rewards = {"actor": 0.0, "critic": 0.0}
        for opponent_name, opponent in self.opponents.items():
            self.val_env.get_wrapper_attr("set_opponent")(opponent)
            # eval actor
            agents = {"actor": self.actor, "critic": self.critic}
            for agent_name, agent in agents.items():
                self.val_env.reset(
                    seed=self.cfg.seed,
                    options={"name_prefix": f"{agent_name}_{opponent_name}", "epoch": self.current_epoch},
                )
                terminated, truncated = False, False
                while not (terminated or truncated):
                    # gymnasium 1.x wrappers no longer forward attributes, agents need the raw env
                    action = agent.get_action(self.val_env.unwrapped)  # type: ignore[operator]
                    _, _, terminated, truncated, info = self.val_env.step(action)
                self.log(
                    f"{agent_name}_reward_{opponent_name}",
                    torch.tensor(float(info["episode"]["r"])),
                    prog_bar=False,
                    batch_size=1,
                )
                rewards[agent_name] += float(info["episode"]["r"])
        for agent_name, reward in rewards.items():
            self.log(
                f"{agent_name}_reward",
                torch.tensor(reward / len(self.opponents)),
                prog_bar=True,
                batch_size=1,
            )
        self.log(
            "val_reward",
            torch.tensor(np.mean(list(rewards.values())) / len(self.opponents)),
            prog_bar=False,
            batch_size=1,
        )


if __name__ == "__main__":
    import sys

    if TYPE_CHECKING:
        from loguru import Record
    logger.remove()

    def filter_mcts(record: Record) -> bool:
        if record["name"] is None:
            return False
        return not record["name"].startswith("litrl.algo.mcts")

    logger.add(sys.stdout, filter=filter_mcts)

    from litrl.common.hydra import get_config
    from litrl.train import train

    cfg = get_config(env="connect_four", model="alphago", overrides=["trainer.limit_train_batches=25000"])
    train(cfg)

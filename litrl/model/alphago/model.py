from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Generator, List, Optional, cast

import numpy as np
import numpy.typing as npt
import torch
from gymnasium.spaces import Box, Discrete
from huggingface_hub import hf_hub_download
from torchrl.data import LazyMemmapStorage
from torchrl.data.replay_buffers.replay_buffers import TensorDictReplayBuffer

from litrl.common.dummy_loader import DummyLoader
from litrl.common.huggingface import DATASET_REPO_TYPE
from litrl.env.make import make_env, make_opponent
from litrl.env.typing import SingleAgentEnv
from litrl.model.alphago.actor import Actor
from litrl.model.alphago.critic import Critic
from litrl.model.alphago.experience import Experience
from litrl.model.alphago.gen_dataset import gen_dataset
from litrl.model.base_module import LitRLModule
from litrl.schema.model import AlphaGoConfigSchema

if TYPE_CHECKING:
    from lightning.pytorch.utilities.types import OptimizerLRScheduler
    from tensordict import TensorDictBase
    from torch.utils.data import DataLoader

    from litrl.common.agent import Agent
    from litrl.schema.env import EnvSchema

ObsType = npt.NDArray[np.float64]
Mask = Optional[npt.NDArray[np.int8]]
ProcessedObsType = torch.Tensor
ActionType = np.int64
InfoType = Dict[str, Any]
EnvType = SingleAgentEnv[Any, Any]


class AlphaGo(LitRLModule[AlphaGoConfigSchema[EnvType]]):
    def __init__(
        self,
        cfg: AlphaGoConfigSchema[EnvType],
        env_cfg: EnvSchema,
    ) -> None:
        self.save_hyperparameters()
        super().__init__()
        self.automatic_optimization = False
        self.cfg = cfg
        self.env_cfg = env_cfg
        torch.manual_seed(self.cfg.seed)
        # Each opponent and the dataset's two agents draw from their own stream: seed + 1, seed + 2, ...
        self.env = make_env(env_cfg, val=False, opponent_seed=self.cfg.seed + 1)
        self.env.reset(seed=self.cfg.seed)
        self.val_env = make_env(env_cfg, val=True, opponent_seed=self.cfg.seed + 2)

        self.actor_criterion = torch.nn.CrossEntropyLoss()
        self.critic_criterion = torch.nn.MSELoss()
        self.opponents: dict[str, Agent[Any, int]] = {
            opponent.name: make_opponent(opponent, self.cfg.seed + 5 + index)
            for index, opponent in enumerate(self.cfg.val_opponents)
        }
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
        self.buffer = TensorDictReplayBuffer(
            storage=LazyMemmapStorage(max_size=self.cfg.buffer.max_size),
            batch_size=self.cfg.buffer.batch_size,
        )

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
        # A resumed run already holds the dataset of its checkpoint.
        if len(self.buffer) == 0:
            if self.cfg.dataset is None:
                experience = gen_dataset(buffer_size=self.cfg.warm_start_steps, seed=self.cfg.seed + 3)
            else:
                experience = self._published_experience(self.cfg.dataset)
            self.buffer.extend(experience.to_tensordict())  # type: ignore[attr-defined]
        return self.buffer  # type: ignore[no-any-return]

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Take the dataset back from the training loop's state; a published checkpoint has none."""
        super().on_load_checkpoint(checkpoint)
        if "loops" in checkpoint:
            (buffer_state,) = checkpoint["loops"]["fit_loop"]["state_dict"]["combined_loader"]
            self.buffer.load_state_dict(buffer_state)

    @staticmethod
    def _published_experience(dataset: str) -> Experience:
        """Fetch an MCTS dataset from the Hugging Face dataset repository."""
        path = hf_hub_download(repo_id=os.environ["HF_DATASET_REPO"], repo_type=DATASET_REPO_TYPE, filename=dataset)
        with Path(path).open("rb") as f:
            # The dataset is a pickled tensorclass from our own HF dataset repo, not a plain state dict.
            experience: Experience = torch.load(f, weights_only=False)  # nosec B614
        return experience

    def val_dataloader(self) -> DataLoader[Generator[None, None, None]]:
        """Return a dummy dataset that will be ignored."""
        return DummyLoader()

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
                pairing_reward = 0.0
                for game in range(self.cfg.val_episodes):
                    self.val_env.reset(
                        # Seeded once per pairing: the seats then vary between its games, in the same order every epoch.
                        seed=self.cfg.seed if game == 0 else None,
                        options={
                            "name_prefix": f"{agent_name}_{opponent_name}",
                            "epoch": self.current_epoch,
                            "record": game == 0,  # one video per pairing
                        },
                    )
                    terminated, truncated = False, False
                    while not (terminated or truncated):
                        # gymnasium 1.x wrappers no longer forward attributes, agents need the raw env
                        action = agent.get_action(self.val_env.unwrapped)  # type: ignore[operator]
                        _, _, terminated, truncated, info = self.val_env.step(action)
                    pairing_reward += float(info["episode"]["r"]) / self.cfg.val_episodes
                self.log(
                    f"{agent_name}_reward_{opponent_name}",
                    torch.tensor(pairing_reward),
                    prog_bar=False,
                    batch_size=1,
                )
                rewards[agent_name] += pairing_reward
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

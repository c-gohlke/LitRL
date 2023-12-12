import random
import warnings
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Generator
import gymnasium as gym
import lightning as L
import hydra
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from gymnasium.spaces import Box, Discrete
from lightning.pytorch.utilities.types import STEP_OUTPUT
from tensordict import tensorclass
from torch import nn
from torch.distributions.categorical import Categorical
from torch.utils.data import DataLoader, Dataset
from torchmetrics import MeanSquaredError
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer
from torchrl.data.replay_buffers.replay_buffers import TensorDictReplayBuffer
from tqdm.auto import tqdm

if TYPE_CHECKING:
    from lightning_rl.algo.sac.config_schema import ModelConfigSchema

ObsType = npt.NDArray[np.float64]
Mask = npt.NDArray[np.int8] | None
ProcessedObsType = torch.Tensor
ActionType = np.int64
InfoType = dict
ILLEGAL_LOGIT = -1e5

class DummyDataset(Dataset):
    def __getitem__(self, index: int) -> Generator[None, None, None]:
        yield None

    def __len__(self) -> int:
        return 1


class Critic(nn.Module):
    def __init__(self, obs_features: int, n_actions: int) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_features, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_features, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.min(self.q1(x), self.q2(x))


class Actor(nn.Module):
    def __init__(self, obs_features: int, n_actions: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_features, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x: torch.Tensor)->torch.Tensor:
        return self.net(x)


@tensorclass
class Experience:
    obs: torch.Tensor
    mask: torch.Tensor | None
    action: torch.Tensor
    next_obs: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor

class SAC(L.LightningModule):
    def __init__(self, cfg: "ModelConfigSchema") -> None:
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters()
        self.env: gym.Env = hydra.utils.instantiate(cfg.env)
        self.val_env: gym.Env = hydra.utils.instantiate(cfg.val_env)
        self.seed_all()
        self.obs, info = self.reset(self.env)
        self.mask = info.get("action_mask")
        self.build_network()
        self.buffer = TensorDictReplayBuffer(
            storage=LazyTensorStorage(max_size=self.cfg.buffer.max_size),
            batch_size=self.cfg.buffer.batch_size,
        )
        self.episode_reward: torch.Tensor = torch.tensor(0.0, dtype=torch.float32)
        self.critic_criterion = MeanSquaredError()
        self.net: torch.nn.Module
        self.automatic_optimization = False
        self.log_alpha = torch.tensor(0.0, requires_grad=True)

    def seed_all(self)->None:
        random.seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)
        self.env.reset(seed=self.cfg.seed)
        self.val_env.reset(seed=self.cfg.seed+1)  # seeds should be different for train and val

    @property
    def alpha(self) -> float:
        return self.log_alpha.exp().item()

    def build_network(self) -> torch.nn.Sequential:
        obs_features = 1
        n_actions, observation_shape = self.get_shapes()
        for dim in observation_shape:
            obs_features *= dim

        self.actor = Actor(obs_features, n_actions)
        self.critic = Critic(obs_features, n_actions)
        self.critic_target = deepcopy(self.critic)

    def experience_step(self, action: ActionType) -> tuple[float, bool]:
        next_obs, reward, terminated, truncated, info = self.env_step(
            self.env, action
        )
        experience = Experience(
            obs=self.obs,
            mask=torch.tensor(self.mask).unsqueeze(0)
            if self.mask is not None
            else None,
            action=torch.tensor(action, dtype=torch.int64).unsqueeze(0),
            next_obs=next_obs,
            reward=torch.tensor(reward, dtype=torch.float32).unsqueeze(0),
            terminated=torch.tensor(terminated, dtype=torch.int8).unsqueeze(0),
            truncated=torch.tensor(truncated, dtype=torch.int8).unsqueeze(0),
            batch_size=(1,),
        )
        self.buffer.extend(experience.to_tensordict())  # pylint: disable=no-member
        if terminated or truncated:
            next_obs, info = self.reset(self.env)
        self.obs = next_obs
        self.mask = info.get("action_mask")
        return reward, terminated or truncated

    def env_step(
        self, env: gym.Env, action: ActionType
    ) -> tuple[ProcessedObsType, float, bool, bool, InfoType]:
        obs, reward, terminated, truncated, info = env.step(action)
        return self.process_obs(obs), reward, terminated, truncated, info

    def get_shapes(self) -> tuple[int, tuple[int, ...]]:
        if not isinstance(self.env.action_space, Discrete):
            raise ValueError(
                self.env.action_space, "env action_space is not Discrete"
            )
        if not isinstance(self.env.observation_space, Box):
            raise ValueError(f"{self.env.observation_space} env observation space is not a Box")
        action_shape = self.env.action_space.n
        observation_shape = self.env.observation_space.shape
        return action_shape, observation_shape

    def get_action(
        self, obs: ProcessedObsType, mask: Mask, random_p: float = 0
    ) -> np.int64:
        if random.random() < random_p:
            return self.random_action(mask)
        logits = self.actor.forward(obs).flatten()
        logits[~mask.astype(bool)] = ILLEGAL_LOGIT
        policy_dist = Categorical(logits=logits)
        action = policy_dist.sample()
        return action.item()

    def acquire_experience(self) -> None:
        reward, done = self.experience_step(
            self.get_action(self.obs, self.mask, random_p=self.cfg.epsilon)
        )
        self.episode_reward += reward
        if done:
            self.log("episode_reward", self.episode_reward, prog_bar=True)
            self.episode_reward = torch.tensor(0.0, dtype=torch.float32)

    def training_step(self, batch, _):
        actor_optimizer, critic_optimizer, alpha_optimizer = self.optimizers()
        self.acquire_experience()

        # CRITIC training
        with torch.no_grad():
            logits = self.actor(batch["next_obs"])
            next_q = self.critic_target(batch["next_obs"])
            log_prob = F.log_softmax(logits, dim=1)
            action_probs = Categorical(logits=logits).probs
            action_values = next_q - self.alpha * log_prob
            next_q_target = (action_probs * action_values).sum(1)  # weighted averaging
            q_target = (
                batch["reward"]
                + (1 - batch["terminated"]) * self.cfg.gamma * next_q_target
            )

        q1 = (
            self.critic.q1(batch["obs"])
            .gather(1, batch["action"].unsqueeze(1))
            .squeeze(1)
        )
        q2 = (
            self.critic.q2(batch["obs"])
            .gather(1, batch["action"].unsqueeze(1))
            .squeeze(1)
        )

        critic_loss = self.critic_criterion(q1, q_target) + self.critic_criterion(q2, q_target)
        critic_optimizer.zero_grad()
        self.manual_backward(critic_loss)
        critic_optimizer.step()

        # ACTOR training
        logits = self.actor(batch["obs"])
        log_prob = F.log_softmax(logits, dim=1)
        action_probs = Categorical(logits=logits).probs
        with torch.no_grad():
            q = self.critic(batch["obs"])
        actor_loss = (action_probs * ((self.alpha * log_prob) - q)).mean()
        actor_optimizer.zero_grad()
        self.manual_backward(actor_loss)
        actor_optimizer.step()

        # ALPHA training
        alpha_loss = (
            action_probs.detach()
            * (-self.log_alpha.exp() * (log_prob + self.cfg.target_entropy).detach())
        ).mean()
        alpha_optimizer.zero_grad()
        self.manual_backward(alpha_loss)
        alpha_optimizer.step()

    def configure_optimizers(self):
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.lr)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=self.cfg.lr
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.cfg.lr)
        return self.actor_optimizer, self.critic_optimizer, self.alpha_optimizer

    def on_train_epoch_end(self) -> None:
        self.log("buffer_size", torch.tensor(float(len(self.buffer))))
        return super().on_train_epoch_end()

    def reset(self, env: gym.Env) -> tuple[ProcessedObsType, InfoType]:
        obs, info = env.reset()
        return self.process_obs(obs), info

    @torch.no_grad()
    def validation_step(self, batch: Any) -> None:
        del batch
        obs, info = self.reset(self.val_env)
        terminated, truncated = False, False
        while not (terminated or truncated):
            action = self.get_action(obs, info.get("action_mask"))
            obs, _, terminated, truncated, info = self.env_step(
                self.val_env, action
            )
        self.log(
            "val_reward",
            torch.tensor(info["episode"]["r"].item()),
            prog_bar=True,
            batch_size=1,
        )

    def random_action(self, mask: Mask) -> ActionType:
        return self.env.action_space.sample(mask)

    def train_dataloader(self):
        for _ in (pbar := tqdm(range(int(self.cfg.warm_start_steps)))):
            pbar.set_description("Warm start, collecting experience with random policy")
            action = self.random_action(self.mask)
            self.experience_step(action)
        return self.buffer

    def val_dataloader(self):
        """Return a dummy dataset that will be ignored"""
        warnings.filterwarnings("ignore", message=".*does not have many workers.*")
        return DataLoader(DummyDataset(), collate_fn=lambda x: x)

    @staticmethod
    def process_obs(obs: ObsType) -> ProcessedObsType:
        return torch.tensor(obs.flatten(), dtype=torch.float32).unsqueeze(0)

    def polyak_update(
        self, source: torch.nn.Module, target: torch.nn.Module, tau: float
    ) -> None:
        for source_param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(
                tau * source_param.data + (1 - tau) * target_param.data
            )

    def on_train_batch_end(
        self, outputs: STEP_OUTPUT, batch: Any, batch_idx: int
    ) -> None:
        self.polyak_update(self.critic, self.critic_target, self.cfg.tau)
        return super().on_train_batch_end(outputs, batch, batch_idx)
from __future__ import annotations

import math
import warnings
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Dict, Generator, Generic, List, Optional, TypeVar, cast

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from gymnasium.spaces import Box, Discrete
from lightning.pytorch.core.optimizer import LightningOptimizer
from loguru import logger
from tensordict import TensorDictBase, tensorclass
from torch import nn
from torch.distributions.categorical import Categorical
from torchmetrics import MeanSquaredError
from torchmetrics.aggregation import RunningMean
from torchrl.data import LazyMemmapStorage
from torchrl.data.replay_buffers.replay_buffers import TensorDictReplayBuffer

from litrl.common.constants import ILLEGAL_LOGIT
from litrl.common.dummy_loader import DummyLoader
from litrl.common.observation import process_obs
from litrl.env.make import make_env
from litrl.env.typing import SingleAgentEnv
from litrl.model.base_module import LitRLModule
from litrl.schema.model import NetworkType, SacConfigSchema

# pylint: disable=duplicate-code
if TYPE_CHECKING:
    from lightning.pytorch.utilities.types import STEP_OUTPUT
    from torch.optim import Optimizer
    from torch.utils.data import DataLoader

    from litrl.schema.env import EnvSchema
ObsType = npt.NDArray[np.float64]
Mask = Optional[npt.NDArray[np.int8]]
ProcessedObsType = torch.Tensor
ActionType = np.int64
InfoType = Dict[str, Any]
# pylint: enable=duplicate-code

EnvType = SingleAgentEnv[Any, np.int64]
TRAIN_REWARD = "train_reward"  # checkpoint key of the running training reward


ModelSchemaType = TypeVar("ModelSchemaType", bound=SacConfigSchema[EnvType])


def init_module(
    observation_shape: tuple[int, ...],
    hidden_size: int,
    n_actions: np.int64,
    n_hidden_layers: int,
    network: NetworkType,
) -> nn.Sequential:
    """Build the network the config asks for: `mlp` on the flattened observation, `cnn` on stacked frames."""
    layers: list[nn.Module]
    if network is NetworkType.MLP:
        layers = [
            nn.Linear(math.prod(observation_shape), hidden_size),
            nn.ReLU(),
        ]
    else:
        conv = nn.Sequential(
            nn.Conv2d(observation_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.Flatten(),
        )
        with torch.inference_mode():
            output_dim = conv(torch.zeros(1, *observation_shape)).shape[1]
        layers = [
            conv,
            nn.ReLU(),
            nn.Linear(output_dim, hidden_size),
            nn.ReLU(),
        ]
    for _ in range(n_hidden_layers):
        layers.extend(
            [
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
            ],
        )
    layers.append(nn.Linear(hidden_size, int(n_actions)))
    return nn.Sequential(
        *layers,
    )


class Critic(nn.Module):
    def __init__(  # noqa: PLR0913
        self,
        observation_shape: tuple[int, ...],
        n_actions: np.int64,
        hidden_size: int,
        n_hidden_layers: int,
        network: NetworkType,
    ) -> None:
        super().__init__()
        self.q1 = init_module(observation_shape, hidden_size, n_actions, n_hidden_layers, network)
        self.q2 = init_module(observation_shape, hidden_size, n_actions, n_hidden_layers, network)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.min(self.q1(x), self.q2(x))  # type: ignore[no-any-return]


class Actor(nn.Module):
    def __init__(  # noqa: PLR0913
        self,
        observation_shape: tuple[int, ...],
        n_actions: np.int64,
        hidden_size: int,
        n_hidden_layers: int,
        network: NetworkType,
    ) -> None:
        super().__init__()
        self.net = init_module(observation_shape, hidden_size, n_actions, n_hidden_layers, network)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net.forward(x)  # type: ignore[no-any-return]

    def masked_logits(self, obs: torch.Tensor, mask: npt.NDArray[np.int8] | torch.Tensor | None) -> torch.Tensor:
        """Return the action logits, with illegal actions pushed down so they are never picked.

        Environments hand the mask over as a numpy array, so it is converted here.
        """
        logits: torch.Tensor = self.forward(obs)
        if mask is None:
            return logits
        legal = torch.as_tensor(mask, dtype=torch.bool, device=logits.device).reshape(logits.shape)
        return logits.masked_fill(~legal, ILLEGAL_LOGIT)

    def get_action(self, obs: torch.Tensor, mask: npt.NDArray[np.int8] | torch.Tensor | None) -> int:
        logits = self.masked_logits(obs, mask).flatten()
        policy_dist = Categorical(logits=logits)
        action = policy_dist.sample()
        return action.item()  # type: ignore[no-any-return]

    def greedy_action(self, obs: torch.Tensor, mask: npt.NDArray[np.int8] | torch.Tensor | None) -> int:
        logits = self.masked_logits(obs, mask).flatten()
        return int(logits.argmax().item())


@tensorclass
class Experience:
    obs: torch.Tensor
    mask: torch.Tensor | None
    action: torch.Tensor
    next_obs: torch.Tensor
    next_mask: torch.Tensor | None
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor


class Sac(LitRLModule[ModelSchemaType], Generic[ModelSchemaType]):
    def __init__(
        self,
        cfg: ModelSchemaType,
        env_cfg: EnvSchema,
    ) -> None:
        logger.info(f"Initializing {self.__class__.__name__} model")
        super().__init__()
        self.cfg = cfg
        self.env_cfg = env_cfg
        self.save_hyperparameters()
        # The opponents draw from their own streams, apart from the two that `seed_all` gives the envs.
        self.env = make_env(env_cfg, val=False, opponent_seed=cfg.seed + 2)
        self.val_env = make_env(env_cfg, val=True, opponent_seed=cfg.seed + 3)
        if not isinstance(self.env.action_space, Discrete):
            raise TypeError
        # A discrete policy's entropy lies in [0, log(n_actions)]: aim for a fraction of that maximum.
        self.target_entropy = cfg.target_entropy_scale * math.log(int(self.env.action_space.n))
        self.seed_all()
        self.obs, info = self.reset(self.env)
        self.mask = info.get("action_mask")
        self.build_network()
        self.buffer = TensorDictReplayBuffer(
            storage=LazyMemmapStorage(max_size=self.cfg.buffer.max_size),
            batch_size=self.cfg.buffer.batch_size,
        )
        self.critic_criterion = MeanSquaredError()
        # fake warning in torchmetrics 1.2.1
        warnings.filterwarnings(
            "ignore",
            message=".*The ``compute`` method of metric MeanMetric was*",
            module="torchmetrics",
        )
        self.train_reward_metric = RunningMean(window=100)
        self.net: torch.nn.Module
        self.automatic_optimization = False
        # A parameter, so that it is saved in checkpoints and follows the module to its device.
        self.log_alpha = torch.nn.Parameter(torch.tensor(0.0))

    def teardown(self, stage: str) -> None:
        self.env.close()
        self.val_env.close()
        super().teardown(stage)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Save the running training reward, which torchmetrics keeps out of the module's weights."""
        super().on_save_checkpoint(checkpoint)
        checkpoint[TRAIN_REWARD] = {
            "states": self.train_reward_metric.metric_state,
            "num_vals_seen": self.train_reward_metric._num_vals_seen,  # noqa: SLF001
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Take the running training reward back; a checkpoint without one leaves it empty."""
        super().on_load_checkpoint(checkpoint)
        if TRAIN_REWARD in checkpoint:
            for name, value in checkpoint[TRAIN_REWARD]["states"].items():
                setattr(self.train_reward_metric, name, value)
            self.train_reward_metric._num_vals_seen = checkpoint[TRAIN_REWARD]["num_vals_seen"]  # noqa: SLF001

    def seed_all(self) -> None:
        self.np_random = np.random.default_rng(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)
        self.env.reset(seed=self.cfg.seed)
        # Resetting an env does not seed its action space, which the warm start samples from.
        self.env.action_space.seed(self.cfg.seed)
        self.val_env.reset(
            seed=self.cfg.seed + 1,
        )  # seeds should be different for train and val

    @property
    def alpha(self) -> float:
        return self.log_alpha.exp().item()

    def build_network(self) -> None:
        n_actions, observation_shape = self.get_shapes()

        self.actor = Actor(
            observation_shape,
            n_actions,
            self.cfg.hidden_size,
            self.cfg.n_hidden_layers,
            self.cfg.network,
        )
        self.critic = Critic(
            observation_shape,
            n_actions,
            self.cfg.hidden_size,
            self.cfg.n_hidden_layers,
            self.cfg.network,
        )
        self.critic_target = deepcopy(self.critic)

    def experience_step(self, action: ActionType) -> torch.Tensor | None:
        next_obs, reward, terminated, truncated, info = self.env_step(self.env, action)
        next_mask = info.get("action_mask")
        experience = Experience(  # type: ignore[call-arg]
            obs=self.obs,
            mask=torch.tensor(self.mask).unsqueeze(0) if self.mask is not None else None,
            action=torch.tensor(action, dtype=torch.int64).unsqueeze(0),
            next_obs=next_obs,
            next_mask=torch.tensor(next_mask).unsqueeze(0) if next_mask is not None else None,
            reward=torch.tensor(reward, dtype=torch.float32).unsqueeze(0),
            terminated=torch.tensor(terminated, dtype=torch.int8).unsqueeze(0),
            truncated=torch.tensor(truncated, dtype=torch.int8).unsqueeze(0),
            batch_size=(1,),
        )
        self.buffer.extend(experience.to_tensordict())  # type: ignore[attr-defined]  # pylint: disable=no-member
        if terminated or truncated:
            episode_reward = torch.tensor(float(info["episode"]["r"]))
            next_obs, info = self.reset(self.env)
        else:
            episode_reward = None
        self.obs = next_obs
        self.mask = info.get("action_mask")
        return episode_reward

    def env_step(
        self,
        env: SingleAgentEnv[Any, Any],
        action: ActionType,
    ) -> tuple[ProcessedObsType, float, bool, bool, InfoType]:
        obs, reward, terminated, truncated, info = env.step(action)
        return self.process_obs(obs), reward, terminated, truncated, info

    def get_shapes(self) -> tuple[np.int64, tuple[int, ...]]:
        if not isinstance(self.env.action_space, Discrete):
            raise TypeError(self.env.action_space, "env action_space is not Discrete")
        if not isinstance(self.env.observation_space, Box):
            msg = f"{self.env.observation_space} env observation space is not a Box"
            raise TypeError(
                msg,
            )
        n_actions = self.env.action_space.n
        observation_shape = self.env.observation_space.shape
        return n_actions, observation_shape

    def acquire_experience(self) -> None:
        if self.np_random.random() < self.cfg.epsilon:
            action = self.random_action(self.mask)
        else:
            # Observations are kept on the CPU for the replay buffer, the networks may be elsewhere.
            action = np.int64(self.actor.get_action(self.obs.to(self.device), self.mask))
        episode_reward = self.experience_step(action)
        if episode_reward is not None:
            self.train_reward_metric.update(episode_reward)
            self.log(
                "episode_reward",
                self.train_reward_metric.compute(),
                prog_bar=True,
            )

    def training_step(self, tensordict: TensorDictBase, _: int) -> None:
        # The buffer stores plain tensordicts: torchrl can neither sample nor checkpoint tensorclass storage.
        batch = Experience.from_tensordict(tensordict.exclude("index"))  # type: ignore[attr-defined]
        optimizers = cast(List[LightningOptimizer], self.optimizers())
        actor_optimizer, critic_optimizer, alpha_optimizer = optimizers
        self.acquire_experience()

        # CRITIC training
        with torch.no_grad():
            # Illegal actions get no probability, in the target as when acting.
            logits = self.actor.masked_logits(batch.next_obs, batch.next_mask)
            next_q = self.critic_target(batch.next_obs)
            log_prob = F.log_softmax(logits, dim=1)
            action_probs: torch.Tensor = Categorical(logits=logits).probs
            action_values = next_q - self.alpha * log_prob
            next_q_target = (action_probs * action_values).sum(1)  # weighted averaging
            q_target = batch.reward + (1 - batch.terminated) * self.cfg.gamma * next_q_target

        q1: torch.Tensor = self.critic.q1(batch.obs)
        q1 = q1.gather(1, batch.action.unsqueeze(1)).squeeze(1)

        q2: torch.Tensor = self.critic.q2(batch.obs)
        q2 = q2.gather(1, batch.action.unsqueeze(1)).squeeze(1)

        critic_loss = self.critic_criterion(q1, q_target) + self.critic_criterion(
            q2,
            q_target,
        )
        critic_optimizer.zero_grad()
        self.manual_backward(critic_loss)
        critic_optimizer.step()

        # ACTOR training
        logits = self.actor.masked_logits(batch.obs, batch.mask)
        log_prob = F.log_softmax(logits, dim=1)
        action_probs = Categorical(logits=logits).probs
        with torch.no_grad():
            q = self.critic(batch.obs)
        actor_loss = (action_probs * ((self.alpha * log_prob) - q)).mean()
        actor_optimizer.zero_grad()
        self.manual_backward(actor_loss)
        actor_optimizer.step()

        # ALPHA training
        action_p = action_probs.detach()
        entropy_error = (log_prob + self.target_entropy).detach()
        alpha_loss = (action_p * (-self.log_alpha.exp() * entropy_error)).mean()
        alpha_optimizer.zero_grad()
        self.manual_backward(alpha_loss)
        alpha_optimizer.step()

    def configure_optimizers(self) -> tuple[Optimizer, ...]:
        actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.lr)
        critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.lr)
        alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.cfg.lr)
        return actor_optimizer, critic_optimizer, alpha_optimizer

    def reset(self, env: EnvType, options: dict[str, Any] | None = None) -> tuple[ProcessedObsType, InfoType]:
        obs, info = env.reset(options=options)
        return self.process_obs(obs), info

    @torch.no_grad()
    def validation_step(self, batch: Any) -> torch.Tensor:
        """Play the validation episodes and return their mean reward."""
        del batch
        total_reward = 0.0
        for episode in range(self.cfg.val_episodes):
            # The validation env names its video after the epoch; the upload picks the best epoch's video by that name.
            obs, info = self.reset(self.val_env, options={"epoch": self.current_epoch, "record": episode == 0})
            terminated, truncated = False, False
            while not (terminated or truncated):
                action = self.actor.greedy_action(obs.to(self.device), info.get("action_mask"))
                obs, _, terminated, truncated, info = self.env_step(
                    self.val_env,
                    np.int64(action),
                )
            total_reward += float(info["episode"]["r"])

        val_reward = torch.tensor(total_reward / self.cfg.val_episodes)
        self.log("val_reward", val_reward, prog_bar=True, batch_size=1)
        return val_reward

    def random_action(self, mask: Mask) -> ActionType:
        return self.env.action_space.sample(mask)  # type: ignore[no-any-return]  # the action type is not in the env's type

    def train_dataloader(self) -> DataLoader[Experience]:
        # A resumed run already holds the experience of its checkpoint.
        if self.cfg.warm_start_steps is not None and len(self.buffer) == 0:
            logger.info(f"Warm start, collecting {int(self.cfg.warm_start_steps)} steps with a random policy")
            for _ in range(int(self.cfg.warm_start_steps)):
                action = self.random_action(self.mask)
                self.experience_step(action)
        return self.buffer  # type: ignore[no-any-return]

    def val_dataloader(self) -> DataLoader[Generator[None, None, None]]:
        """Return a dummy dataset that will be ignored."""
        return DummyLoader()

    def process_obs(self, obs: ObsType) -> ProcessedObsType:
        if self.cfg.network is NetworkType.CNN:  # stacked frames of pixel values, e.g. breakout
            return torch.tensor(obs, dtype=torch.float32).unsqueeze(0) / 255
        return process_obs(obs)

    def polyak_update(
        self,
        source: torch.nn.Module,
        target: torch.nn.Module,
        tau: float,
    ) -> None:
        for source_param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(
                tau * source_param.data + (1 - tau) * target_param.data,
            )

    def on_train_batch_end(
        self,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self.polyak_update(self.critic, self.critic_target, self.cfg.tau)
        return super().on_train_batch_end(outputs, batch, batch_idx)

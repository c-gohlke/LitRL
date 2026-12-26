from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from litrl.env.static_opponent import StaticOpponentEnv
from litrl.env.typing import SingleAgentEnv
from litrl.model.sac.agents import SacMultiAgent, SacStochasticAgent
from litrl.model.sac.model import Sac
from litrl.schema.model import MultiagentConfigSchema

if TYPE_CHECKING:
    from litrl.common.agent import Agent
    from litrl.schema.env import EnvSchema

EnvType = SingleAgentEnv[Any, Any]
OPPONENT_ACTOR = "opponent_actor"  # checkpoint key of the self-play opponent's weights


class MaSac(Sac[MultiagentConfigSchema[EnvType]]):
    def __init__(
        self,
        cfg: MultiagentConfigSchema[EnvType],
        env_cfg: EnvSchema,
    ) -> None:
        super().__init__(cfg, env_cfg)

    def get_opponent(self, env: EnvType) -> Agent[Any, Any]:
        return cast(StaticOpponentEnv[Any, Any], env).opponent

    def update_actor(self, env: EnvType) -> None:
        opponent = self.get_opponent(env)
        if isinstance(opponent, SacMultiAgent):
            logger.info("Updating the opponent")
            opponent.update(deepcopy(self.actor))
            return
        # Any other opponent (the default is a random one) cannot take the actor, so it is replaced.
        logger.info(f"replacing opponent {opponent} with a SAC agent")
        cast(StaticOpponentEnv[Any, Any], env).opponent = SacStochasticAgent(deepcopy(self.actor))

    def update_train_opponent_if_good_training_performance(self) -> None:
        score = self.train_reward_metric.compute()
        if (
            score > self.cfg.update_opponent_score
            and self.train_reward_metric._num_vals_seen >= self.train_reward_metric.window  # noqa: SLF001
        ):
            logger.debug(
                f"Running training {score} > {self.cfg.update_opponent_score}, updating training opponent",
            )
            self.update_actor(self.env)
            self.train_reward_metric.reset()

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Save the self-play opponent, which lives in the env and not in the module's weights."""
        super().on_save_checkpoint(checkpoint)
        opponent = self.get_opponent(self.env)
        if isinstance(opponent, SacMultiAgent):
            checkpoint[OPPONENT_ACTOR] = opponent._actor.state_dict()  # noqa: SLF001

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Play against the opponent of the checkpoint; without one, the env keeps the opponent of its config."""
        super().on_load_checkpoint(checkpoint)
        if OPPONENT_ACTOR in checkpoint:
            actor = deepcopy(self.actor)
            actor.load_state_dict(checkpoint[OPPONENT_ACTOR])
            cast(StaticOpponentEnv[Any, Any], self.env).opponent = SacStochasticAgent(actor)

    def on_train_epoch_end(self) -> None:
        self.update_train_opponent_if_good_training_performance()
        super().on_train_epoch_end()

    def on_validation_epoch_end(self) -> None:
        super().on_validation_epoch_end()

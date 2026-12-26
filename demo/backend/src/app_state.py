from __future__ import annotations

from functools import cache
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    from litrl.env.connect_four import ConnectFour, ConnectFourAgentID

from litrl import make_multiagent
from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfigBuilder
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.common.agent import Agent, RandomMultiAgent
from litrl.common.load import best_run_id, load
from litrl.env.typing import PettingZooId
from litrl.model.sac.agents import SacDeterministicAgent
from litrl.model.typing import ModelId
from src.typing import AgentType, CpuConfig, GridResponseType, Player, RolloutPolicy

DEFAULT_SIMULATIONS = 50
ROLLOUT_SEED = 123  # every MCTS bot draws its random rollouts from the same stream
VISITOR: ConnectFourAgentID = "player_0"  # the visitor opens every game, the bot replies


@cache
def best_sac_agent() -> SacDeterministicAgent:
    """Load the best published Connect Four policy once; every game shares it, as it keeps no state between moves."""
    model = load(PettingZooId.CONNECT_FOUR, ModelId.MASAC, best_run_id(PettingZooId.CONNECT_FOUR, ModelId.MASAC))
    return SacDeterministicAgent(model.actor)


class AppState:
    """One visitor's game: its board, its opponent and the opponent's settings."""

    env: ConnectFour
    cpu_config: CpuConfig
    agent: Agent[Any, int] | None = None

    def __init__(self) -> None:
        self.env = make_multiagent(id=PettingZooId.CONNECT_FOUR, render_mode="rgb_array")
        self.env.reset(seed=123)
        self.lock = Lock()  # held while a move or a restart changes the game
        self.human: ConnectFourAgentID = "player_0"  # the visitor opens every game, the bot replies

        self.cpu_config: CpuConfig = CpuConfig(agent_type=AgentType.MCTS, simulations=500)
        self.set_agent(self.cpu_config)  # TODO in properties setter.

    def set_config(self, cpu_config: CpuConfig) -> None:
        logger.info(f"new cpu_config: {cpu_config}")
        if cpu_config != self.cpu_config:
            self.set_agent(cpu_config)
            self.cpu_config = cpu_config
        else:
            logger.info("cpu_config unchanged")

    def create_rollout(self, rollout_policy: RolloutPolicy | None) -> Agent[Any, Any]:
        if rollout_policy == RolloutPolicy.SAC:
            return best_sac_agent()
        return RandomMultiAgent(np.random.default_rng(seed=ROLLOUT_SEED))

    def can_reuse_mcts_computations(self, cpu_config: CpuConfig) -> bool:
        return (
            self.agent is not None
            and isinstance(self.agent, MCTSAgent)
            and self.agent.mcts is not None
            and self.cpu_config.agent_type == AgentType.MCTS
            and self.cpu_config.rollout_policy == cpu_config.rollout_policy
        )

    def set_agent(self, cpu_config: CpuConfig) -> None:
        if cpu_config.agent_type == AgentType.MCTS:
            if not self.can_reuse_mcts_computations(cpu_config):
                # fmt: off
                mcts_config = (
                    MCTSConfigBuilder()
                    .set_simulations(cpu_config.simulations or DEFAULT_SIMULATIONS)
                    .set_evaluation_strategy(VanillaRollout(rollout_agent=self.create_rollout(cpu_config.rollout_policy)))
                ).build()
                # fmt: on
                self.agent = MCTSAgent(cfg=mcts_config)
                logger.debug("set_agent: MCTSAgent")
            else:
                if self.agent is None or not isinstance(self.agent, MCTSAgent) or self.agent.mcts is None:
                    raise ValueError
                # same rollout policy: keep the search tree, only the budget changes
                self.agent.mcts.cfg.simulations = cpu_config.simulations or DEFAULT_SIMULATIONS
        elif cpu_config.agent_type == AgentType.RANDOM:
            self.agent = RandomMultiAgent()
        elif cpu_config.agent_type == AgentType.SAC:
            self.agent = best_sac_agent()  # type: ignore[assignment]  # its actions are np.int64
        else:
            msg = f"cpu_config.name: {cpu_config.agent_type}"
            raise NotImplementedError(msg)

    def get_action(self) -> int:
        if self.agent is None:
            raise ValueError
        return self.agent.get_action(env=self.env)

    def is_humans_turn(self) -> bool:
        return self.env.agent_selection == self.human

    def is_legal(self, action: int) -> bool:
        mask = self.env.observe(self.env.agent_selection)["action_mask"]
        return 0 <= action < len(mask) and bool(mask[action])

    def step(self, action: int) -> GridResponseType:
        if isinstance(self.agent, MCTSAgent):
            self.agent.step(self.env, action)
        else:
            self.env.step(action)
        return self.observe()

    def reset(self) -> GridResponseType:
        if isinstance(self.agent, MCTSAgent):
            self.agent.reset(self.env)
        else:
            self.env.reset()
        return self.observe()

    def observe(self) -> GridResponseType:
        obs = self.env.observe("player_1")
        done = bool(
            self.env.terminations[self.env.agent_selection] or self.env.truncations[self.env.agent_selection],
        )  # TODO why needed?
        return GridResponseType(
            grid=obs["observation"].tolist(),
            outcome=float(self.env.rewards[VISITOR]) if done else None,
            turn=None if done else Player.HUMAN if self.is_humans_turn() else Player.BOT,
        )

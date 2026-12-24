from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

from litrl.algo.mcts.backpropagate import VanillaBackpropagate
from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.mcts_config import MCTSConfig, MCTSConfigBuilder
from litrl.algo.mcts.select import VanillaSelection
from litrl.algo.mcts.typing import MultiAgentMctsEnv
from litrl.common.agent import Agent
from litrl.env.connect_four import ConnectFour

if TYPE_CHECKING:
    from litrl.algo.mcts.node import Root
    from litrl.schema.agent import MCTSConfigSchema


class MCTSAgent(Agent[MultiAgentMctsEnv, int]):
    def __init__(
        self,
        cfg: MCTSConfig | MCTSConfigSchema | None = None,
        *,
        prompt_action: bool = False,
    ) -> None:
        if cfg is None:
            cfg = MCTSConfigBuilder().build()
        elif not isinstance(cfg, MCTSConfig):
            # Hydra configs only carry `simulations`; the strategies and seed keep their defaults.
            cfg = MCTSConfigBuilder().set_simulations(cfg.simulations).build()
        super().__init__()
        self._cfg = cfg
        self._prompt_action = prompt_action
        self.mcts: MCTS | None = None
        self.game_root: Root | None = None

    def get_action(self, env: MultiAgentMctsEnv) -> int:
        logger.debug("MCTS get action called")
        # the env can be updated externally, which in turn updates the root's env.
        # them being equal does not guarantee consistency.
        # TODO make this cleaner
        if not isinstance(env, ConnectFour):
            raise NotImplementedError

        # TODO check if the environment state is the same!
        if self.mcts is None or env.episode_steps != self.mcts.root.depth:
            logger.warning("MCTS is being reset")
            if self.mcts is None:
                logger.warning("self.mcts is None")
            else:
                logger.warning(f"{env != self.mcts.root.env} {self.mcts.root.depth} {env.episode_steps}")
            self.mcts = MCTS(env, self._cfg)

            # keep the original root in memory in case the environment is reset. Enables reuse the computations.
            if self.mcts.root.depth == 0:
                self.game_root = self.mcts.root

        action = self.mcts.get_action()
        if self._prompt_action:
            input("Opponent's turn, press enter to continue")
        logger.debug(f"action is: {action}")
        return action

    def __str__(self) -> str:
        return self.__class__.__name__ + "|" + str(self._cfg)

    def step(self, env: MultiAgentMctsEnv, action: int) -> None:
        """Play `action` on the environment and follow it in the tree."""
        env.step(action)
        self.on_step(env, action)

    def on_step(self, env: MultiAgentMctsEnv, action: int) -> None:
        """Move the root to the position after `action`, keeping the search done below it."""
        logger.debug(f"informed of action {action}")
        if self.mcts is None:
            return
        if env.episode_steps != self.mcts.root.depth + 1 or action not in self.mcts.root.edges:
            self.mcts = None  # the tree is not at the position the action was played from
            return
        logger.debug(f"root depth {self.mcts.root.depth}, visits {self.mcts.root.visits}")
        self.mcts.root = self.mcts.root.new_root(action, env)
        logger.debug(f"new root depth {self.mcts.root.depth}, new visits {self.mcts.root.visits}")
        self._sync_root_depth(self.mcts)
        if len(self.mcts.root.edges) == 0:
            # was not expanded, probably small simulation count.
            self.mcts.cfg.expansion_strategy.expand(self.mcts.root.env, self.mcts.root)

    def reset(self, env: MultiAgentMctsEnv) -> None:
        """Reset the environment and go back to the tree of the first position, keeping its search."""
        env.reset()
        if self.mcts is not None and self.game_root is not None:
            self.mcts.root = self.game_root
            # The strategies still hold the depth of the last position of the previous game.
            self._sync_root_depth(self.mcts)

    def on_reset(self, env: MultiAgentMctsEnv) -> None:
        """Start the new game with an empty tree, so that every game is played at the same strength."""
        del env
        self.mcts = None
        self.game_root = None

    @staticmethod
    def _sync_root_depth(mcts: MCTS) -> None:
        """Tell the strategies whose turn it is at the root, they score rewards from that player's perspective."""
        if isinstance(mcts.cfg.selection_strategy, VanillaSelection):
            mcts.cfg.selection_strategy.root_depth = mcts.root.depth
        if isinstance(mcts.cfg.backpropagate_strategy, VanillaBackpropagate):
            mcts.cfg.backpropagate_strategy.root_depth = mcts.root.depth

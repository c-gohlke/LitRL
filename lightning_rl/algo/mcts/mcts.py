from dataclasses import dataclass

import numpy as np
from loguru import logger

from lightning_rl.algo.mcts.node import Node, Root
from lightning_rl.wrappers import StaticOpponentWrapper
from lightning_rl.wrappers.copy_wrapper import CopyWrapper

INFINITY = float("inf")


@dataclass
class MCTSConfig:
    simulations: int = 50
    seed: int = 123


class MCTS:
    def __init__(self, env: StaticOpponentWrapper, cfg: MCTSConfig = MCTSConfig()):
        self._root = Root(env.agent_selection)
        self._root_env = env
        self._cfg = cfg
        self._np_random = np.random.default_rng(seed=cfg.seed)

    def get_action(self) -> int:
        for _ in range(self._cfg.simulations):
            logger.debug(f"Starting simulation {_}")
            self._simulation_env = CopyWrapper(self._root_env)
            node = self._select(self._root)
            self._expand(node)
            reward = self._rollout()
            self._backpropagate(node, reward)
        return self._root.recommend()

    def _select(self, node: Node) -> Node:
        logger.debug(f"Selecting node at depth {node.depth}")
        if node.visits == 0:
            return node
        elif self._simulation_env.agent_selection != self._root.agent_selection:
            action, child = self._np_random.choice(list(node.children.items()))
            _, _, terminated, truncated, _ = self._simulation_env.last()
            if terminated or truncated:
                return child
            else:
                return self._select(child)
        else:
            uncertainties = []
            values = []
            for child in node.children.values():
                uncertainties.append(child.uncertainty)
                values.append(child.value)
            score = np.array(values) + np.array(uncertainties)
            logger.debug(f"scores: {score}")
            action_index = np.argmax(score)
            logger.debug(f"best index is {action_index}")
            action, child = list(node.children.items())[action_index]
            logger.debug(f"Taking action {action}")
            self._simulation_env.step(action)
            _, _, terminated, truncated, _ = self._simulation_env.last()
            if terminated or truncated:
                return child
            else:
                return self._select(child)

    def _expand(self, node: Node):
        legal_actions = self._simulation_env.observe(
            self._simulation_env.agent_selection,
        )["action_mask"]
        actions = np.nonzero(legal_actions)[0]
        logger.debug(f"legal actions: {actions}")
        for action in actions:
            node.add_child(action)

    def _rollout(self):
        obs, reward, terminated, truncated, _ = self._simulation_env.last()
        while not (terminated or truncated):
            action = self._simulation_env.action_space(
                self._simulation_env.agent_selection,
            ).sample(obs["action_mask"])
            self._simulation_env.step(action)
            obs, reward, terminated, truncated, _ = self._simulation_env.last()

        if self._simulation_env.agent_selection != self._root.agent_selection:
            reward *= (
                -1
            )  # flip the sign. Reward observed from the opponent's perspective
        logger.debug(f"Simulation reward is {reward}")
        # use scale from 0 to 1:
        return max(reward, 0)

    def _backpropagate(self, node: Node, reward: float):
        node.visits += 1
        node.reward_sum += reward
        if node.parent:
            self._backpropagate(node.parent, reward)

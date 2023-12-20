from math import sqrt, log
from typing import Self
from lightning_rl.algo.mcts.typing import ActType
from loguru import logger

MIN_REWARD = -1


class Node:
    def __init__(self, parent: Self):
        self.parent = parent
        self.children: dict[ActType, Self] = {}
        self.visits = 0
        self.reward_sum = 0
        self.depth = parent.depth + 1 if parent else 0  # for debugging/plotting
        
    def add_child(self, action: ActType):
        self.children[action] = Node(parent=self)
        
    @property
    def uncertainty(self) -> float:
        if self.visits == 0:
            return float("inf")
        return sqrt(log(self.parent.visits)/self.visits)
    
    @property
    def value(self) -> float:
        if self.visits == 0:
            return MIN_REWARD
        return self.reward_sum / self.visits

class Root(Node):
    def __init__(self, agent_selection: str):
        super().__init__(parent=None)
        self.agent_selection = agent_selection

    def recommend(self)->ActType:
        logger.debug(f"Visits: {[child.visits for child in self.children.values()]}")
        logger.debug(f"Values: {[child.value for child in self.children.values()]}")
        action = max(self.children, key=lambda action: self.children[action].visits)
        logger.debug(f"Recommending action {action} for player {self.agent_selection}")
        return action
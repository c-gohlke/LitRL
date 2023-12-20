from pettingzoo.utils.env import AECEnv
from lightning_rl.common.agent import Agent
from lightning_rl.algo.mcts.mcts import MCTS, MCTSConfig


class MCTSAgent(Agent):
    def __init__(self, cfg: MCTSConfig = MCTSConfig(), *, prompt_action: bool = False):
        super().__init__()
        self._cfg = cfg
        self._prompt_action = prompt_action
        
    def get_action(self, env: AECEnv) -> int:
        mcts = MCTS(env, self._cfg)
        action = mcts.get_action()
        if self._prompt_action:
            input("Opponent's turn, press enter to continue")
        return action
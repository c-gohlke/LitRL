import pytest

from litrl.algo.mcts.agent import MCTSAgent, MCTSConfig
from litrl.algo.mcts.backpropagate import VanillaBackpropagate
from litrl.algo.mcts.expansion import VanillaExpansion
from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.select import VanillaSelection
from litrl.algo.mcts.typing import MctsEnv
from litrl.algo.mcts.value import Winrate


class MCTSFixtures:
    @pytest.fixture()
    def simulations(self) -> int:
        return 7

    @pytest.fixture()
    def mcts_config(self, simulations: int) -> MCTSConfig:
        return MCTSConfig(simulations=simulations)

    @pytest.fixture()
    def mcts_agent(self, mcts_config: MCTSConfig) -> MCTSAgent:
        return MCTSAgent(cfg=mcts_config)

    @pytest.fixture()
    def mcts(self, env: MctsEnv, mcts_config: MCTSConfig) -> MCTS:
        return MCTS(env=env, cfg=mcts_config)

    @pytest.fixture()
    def vanilla_expansion(self) -> VanillaExpansion:
        return VanillaExpansion()

    @pytest.fixture()
    def vanilla_backpropagate(self) -> VanillaBackpropagate:
        return VanillaBackpropagate()

    @pytest.fixture()
    def vanilla_selection(self) -> VanillaSelection:
        return VanillaSelection()

    @pytest.fixture()
    def winrate(self) -> Winrate:
        return Winrate()

    @pytest.fixture()
    def config50(self) -> MCTSConfig:
        return MCTSConfig(simulations=50)

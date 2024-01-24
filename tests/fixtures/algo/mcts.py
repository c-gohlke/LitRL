import pytest

from litrl.algo.mcts.backpropagate import VanillaBackpropagate
from litrl.algo.mcts.expansion import VanillaExpansion
from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.mcts_config import MCTSConfig, MCTSConfigBuilder
from litrl.algo.mcts.select import VanillaSelection
from litrl.algo.mcts.typing import MultiAgentMctsEnv


class MCTSFixtures:
    @pytest.fixture()
    def simulations(self) -> int:
        return 7

    @pytest.fixture()
    def mcts_config(self, simulations: int) -> MCTSConfig:
        return MCTSConfigBuilder().set_simulations(simulations).build()

    @pytest.fixture()
    def mcts(self, env: MultiAgentMctsEnv, mcts_config: MCTSConfig) -> MCTS:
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

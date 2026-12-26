import pytest

from litrl.algo.mcts.mcts_config import MCTSConfigBuilder
from litrl.algo.mcts.rollout import HardcodedRolloutAgent, VanillaRollout


def test_build_without_a_seed_is_refused() -> None:
    with pytest.raises(ValueError, match="set_seed"):
        MCTSConfigBuilder().build()


def test_build_with_an_evaluation_strategy_needs_no_seed() -> None:
    rollout = VanillaRollout(rollout_agent=HardcodedRolloutAgent(actions=iter([3])))
    assert MCTSConfigBuilder().set_evaluation_strategy(rollout).build().evaluation_strategy is rollout

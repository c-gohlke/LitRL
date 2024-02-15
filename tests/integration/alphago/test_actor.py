from litrl.common.load import load
import sys
from loguru import logger
from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfigBuilder
from litrl.algo.mcts.rollout import VanillaRollout
from typing import Any, Callable, TYPE_CHECKING, cast
from functools import partial
from litrl.env.evaluate import evaluate
from litrl.model.alphago.agents import StochasticActor, AlphagoEvaluator
from litrl.env.connect_four import ConnectFour
import pytest

if TYPE_CHECKING:
    from litrl.common.agent import Agent
    from loguru import Record
    from litrl.model.alphago.model import AlphaGo
logger.remove()


def filter_mcts(record: Record) -> bool:
    if record["name"] is None:
        return False
    return not record["name"].startswith("litrl.algo.mcts")


logger.add(sys.stdout, filter=filter_mcts)
RUN_ID = "0f25958ac6e8429186bc79c9e011a4cd"
MODEL = "AlphaGo"
ENV = "ConnectFour-v3"
SEED = 125
SIMULATIONS = 250
EnvType = ConnectFour


def mcts_agent_builder(simulations: int = SIMULATIONS, seed: int = SEED) -> Callable[..., Agent[Any, Any]]:
    return partial(
        MCTSAgent,
        cfg=(MCTSConfigBuilder().set_simulations(simulations).set_seed(seed).build()),
    )


def mcts_critic_builder(simulations: int = SIMULATIONS, seed: int = SEED) -> Callable[..., Agent[Any, Any]]:
    return partial(
        MCTSAgent,
        cfg=(
            MCTSConfigBuilder()
            .set_simulations(simulations)
            .set_evaluation_strategy(AlphagoEvaluator(model.critic))
            .set_seed(seed)
            .build()
        ),
    )


def mcts_agent_rollout_builder(
    agent: Agent[Any, Any], simulations: int = SIMULATIONS, seed: int = SEED
) -> Callable[..., Agent[Any, Any]]:
    return partial(
        MCTSAgent,
        cfg=(
            MCTSConfigBuilder()
            .set_evaluation_strategy(
                VanillaRollout(
                    rollout_agent=agent,
                ),
            )
            .set_simulations(simulations)
            .set_seed(seed)
            .build()
        ),
    )


@pytest.parametrize("agent", [model.actor, model.critic])
def test_rollout_evaluation(agent: Agent) -> None:
    model: AlphaGo = load(env=ENV, model=MODEL, run_id=RUN_ID)
    env = cast(EnvType, model.cfg.env_fabric.instantiate(render_mode="human").unwrapped)

    # TODO add a test and debug this
    winner, _ = evaluate(
        env,
        {
            "player_0": mcts_agent_rollout_builder(agent=agent),
            "player_1": mcts_agent_builder(),
        },
    )
    assert winner == "player_0"

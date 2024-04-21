from __future__ import annotations
import torch
from litrl.common.load import load
import sys
from loguru import logger
from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfigBuilder
from litrl.algo.mcts.rollout import VanillaRollout
from typing import Any, Callable, TYPE_CHECKING, Generator, cast
from functools import partial
from litrl.env.evaluate import evaluate
from litrl.model.alphago.agents import AlphagoEvaluator
from litrl.env.connect_four import ConnectFour
import pytest
from tests.fixtures.env.connect_four import ConnectFourFixtures
from litrl.model.alphago.agents import StochasticActor, AlphagoEvaluator


if TYPE_CHECKING:
    from loguru import Record

    from litrl.common.agent import Agent
    from litrl.model.alphago.actor import Actor
    from litrl.model.alphago.critic import Critic
    from litrl.model.alphago.model import AlphaGo
logger.remove()


def filter_mcts(record: Record) -> bool:
    if record["name"] is None:
        return False
    return not record["name"].startswith("litrl.algo.mcts")


logger.add(sys.stdout, filter=filter_mcts)
SEED = 125
SIMULATIONS = 250
EnvType = ConnectFour


def mcts_agent_builder(simulations: int = SIMULATIONS, seed: int = SEED) -> Callable[..., Agent[Any, Any]]:
    return partial(
        MCTSAgent,
        cfg=(MCTSConfigBuilder().set_simulations(simulations).set_seed(seed).build()),
    )


def mcts_critic_builder(
    critic: Critic, simulations: int = SIMULATIONS, seed: int = SEED
) -> Callable[..., Agent[Any, Any]]:
    return partial(
        MCTSAgent,
        cfg=(
            MCTSConfigBuilder()
            .set_simulations(simulations)
            .set_evaluation_strategy(AlphagoEvaluator(critic))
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


def mcts_critic_builder(
    critic: Critic, simulations: int = SIMULATIONS, seed: int = SEED
) -> Callable[..., Agent[Any, Any]]:
    return partial(
        MCTSAgent,
        cfg=(
            MCTSConfigBuilder()
            .set_simulations(simulations)
            .set_evaluation_strategy(AlphagoEvaluator(critic))
            .set_seed(seed)
            .build()
        ),
    )


class TestAlphaGo(ConnectFourFixtures):
    @pytest.fixture()
    def model(self) -> AlphaGo:
        # return load(env="ConnectFour-v3", model="AlphaGo", run_id="0f25958ac6e8429186bc79c9e011a4cd")  # type: ignore[no-any-return]
        return load(env="ConnectFour-v3", model="AlphaGo", run_id="ea86d89bb516412993358ce0f2fa70b0")  # type: ignore[no-any-return]

    @pytest.fixture()
    def env(self, model: AlphaGo) -> Generator[EnvType, None, None]:
        env = cast(EnvType, model.cfg.val_env_fabric.instantiate().unwrapped)
        yield env
        env.reset(seed=123, options={"agent_started": True})

    @pytest.fixture()
    def actor(self, model: AlphaGo) -> StochasticActor:
        return StochasticActor(model.actor)

    @pytest.fixture()
    def critic(self, model: AlphaGo) -> Critic:
        return model.critic

    def test_rollout(self, actor: Actor, env: EnvType) -> None:
        winner, _ = evaluate(
            env,
            {
                "player_0": mcts_agent_rollout_builder(agent=actor),
                "player_1": mcts_agent_builder(),
            },
        )
        assert winner == "player_0"

    def test_evaluation(self, critic: Critic, env: EnvType) -> None:
        winner, _ = evaluate(
            env,
            {
                "player_0": mcts_critic_builder(critic),
                "player_1": mcts_agent_builder(),
            },
        )
        assert winner == "player_0"

    # fmt: off
    @pytest.mark.parametrize(
        ("connect_four", "min_value"),
        [
            ("board34_p0", 0.55),
            ("board34_p1", 0.55),
            ("board_fork_23_p0", 0.55),
            ("board_fork_23_p1", 0.55)
        ],
        indirect=["connect_four"]
    )
    # fmt: on
    def test_critic(self, critic: Critic, connect_four: ConnectFour, min_value: float) -> None:
        """Winning positions should be evaluated as at least slightly in favour."""
        def to_tensor(obs):
            return torch.tensor(obs["observation"].flatten()).float()
        obs_0 = connect_four.observe("player_0")
        obs_1 = connect_four.observe("player_1")

        value_0 = critic(to_tensor(obs=obs_0)).item()
        logger.warning(value_0)
        value_1 = critic(to_tensor(obs=obs_1)).item()
        logger.warning(value_1)
        raise ValueError(obs_0, obs_1)
        # if connect_four.agent_selection:
        #     value = 1-value
        
        # assert value > min_value

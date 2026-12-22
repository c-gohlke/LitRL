from __future__ import annotations

from typing import Generator

import pytest

# The backend imports its own modules as `src.*`, the enums must come from the same module objects.
from src.app_state import AppState
from src.typing import AgentType, CpuConfig, RolloutPolicy

from litrl.algo.mcts.agent import MCTSAgent


@pytest.fixture()
def app_state() -> Generator[AppState, None, None]:
    AppState._instance = None
    yield AppState()
    AppState._instance = None


def mcts_agent(app_state: AppState) -> MCTSAgent:
    assert isinstance(app_state.agent, MCTSAgent)
    return app_state.agent


def test_new_simulations_apply_before_first_move(app_state: AppState) -> None:
    app_state.set_config(CpuConfig(agent_type=AgentType.MCTS, simulations=7))
    assert mcts_agent(app_state)._cfg.simulations == 7


def test_new_simulations_keep_the_search_tree(app_state: AppState) -> None:
    app_state.set_config(CpuConfig(agent_type=AgentType.MCTS, simulations=7))
    app_state.step(app_state.get_action())
    agent = mcts_agent(app_state)
    tree = agent.mcts
    assert tree is not None

    app_state.set_config(CpuConfig(agent_type=AgentType.MCTS, simulations=11))
    assert app_state.agent is agent
    assert agent.mcts is tree
    assert tree.cfg.simulations == 11


def test_new_rollout_policy_rebuilds_the_agent(app_state: AppState) -> None:
    app_state.set_config(CpuConfig(agent_type=AgentType.MCTS, simulations=7))
    app_state.step(app_state.get_action())
    agent = mcts_agent(app_state)

    app_state.set_config(
        CpuConfig(agent_type=AgentType.MCTS, simulations=11, rollout_policy=RolloutPolicy.RANDOM),
    )
    assert app_state.agent is not agent
    assert mcts_agent(app_state)._cfg.simulations == 11

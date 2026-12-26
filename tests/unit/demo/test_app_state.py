from __future__ import annotations

import pytest

# The backend imports its own modules as `src.*`, the enums must come from the same module objects.
from src.app_state import AppState
from src.typing import AgentType, CpuConfig, RolloutPolicy

from litrl.algo.mcts.agent import MCTSAgent


@pytest.fixture()
def app_state() -> AppState:
    return AppState()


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


DRAW = [5, 5, 5, 0, 5, 4, 4, 6, 6, 3, 5, 1, 3, 5, 2, 1, 2, 3, 0, 4, 1]
DRAW += [4, 3, 0, 2, 2, 2, 1, 0, 0, 0, 2, 1, 6, 1, 3, 4, 4, 3, 6, 6, 6]


@pytest.mark.parametrize(
    ("moves", "outcome"),
    [
        ([], None),
        ([0, 1, 0, 1, 0, 1], None),
        ([0, 1, 0, 1, 0, 1, 0], 1),
        ([6, 0, 5, 0, 6, 0, 5, 0], -1),
        (DRAW, 0),
    ],
    ids=["new game", "in play", "visitor wins", "bot wins", "draw"],
)
def test_outcome_is_the_visitors(app_state: AppState, moves: list[int], outcome: float | None) -> None:
    """The visitor plays the even moves, the bot the odd ones."""
    for move in moves:
        app_state.step(move)
    response = app_state.observe()
    assert response.outcome == outcome
    assert response.done is (outcome is not None)


def test_restart_clears_the_outcome(app_state: AppState) -> None:
    for move in [0, 1, 0, 1, 0, 1, 0]:
        app_state.step(move)
    assert app_state.reset().outcome is None

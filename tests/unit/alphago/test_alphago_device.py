"""The agents get numpy observations from the environment while Lightning may move the networks to a GPU."""

import pytest
import torch

from litrl.env.connect_four import ConnectFour
from litrl.model.alphago.actor import Actor
from litrl.model.alphago.agents import AlphagoEvaluator, StochasticActor
from litrl.model.alphago.critic import Critic
from tests.fixtures.env.connect_four import ConnectFourFixtures

OBS_SIZE = 6 * 7 * 2
N_ACTIONS = 7


def accelerator() -> str | None:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return None


@pytest.mark.skipif(accelerator() is None, reason="needs a GPU to move the networks to")
class TestNetworksOnAccelerator(ConnectFourFixtures):
    def test_actor_picks_a_legal_action(self, connect_four: ConnectFour) -> None:
        actor = Actor(obs_shape=OBS_SIZE, hidden_size=8, n_actions=N_ACTIONS).to(accelerator())
        assert actor.get_action(connect_four) in range(N_ACTIONS)
        assert StochasticActor(actor).get_action(connect_four) in range(N_ACTIONS)

    def test_critic_picks_a_legal_action(self, connect_four: ConnectFour) -> None:
        critic = Critic(obs_shape=OBS_SIZE, hidden_size=8).to(accelerator())
        assert critic.get_action(connect_four) in range(N_ACTIONS)

    def test_evaluator_values_a_position(self, connect_four: ConnectFour) -> None:
        critic = Critic(obs_shape=OBS_SIZE, hidden_size=8).to(accelerator())
        value = AlphagoEvaluator(critic).evaluate(connect_four, as_player=connect_four.agent_selection)
        assert -1 <= value <= 1

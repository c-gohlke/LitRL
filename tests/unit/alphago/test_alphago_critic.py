import pytest
import torch

from litrl.env.connect_four import ConnectFour
from litrl.model.alphago.agents import AlphagoEvaluator
from litrl.model.alphago.critic import Critic
from tests.fixtures.env.connect_four import ConnectFourFixtures

OBS_SIZE = 6 * 7 * 2
MOVER_VALUE = 0.6


class ConstantCritic(Critic):
    """A critic that gives every position the same value for the player about to move."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        del x
        return torch.tensor([MOVER_VALUE])


def test_critic_predicts_outcomes_between_loss_and_win() -> None:
    torch.manual_seed(0)
    critic = Critic(obs_shape=OBS_SIZE, hidden_size=8)
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.mul_(100)  # saturate the network in both directions
    values = critic(torch.randn(256, OBS_SIZE))
    assert values.min() >= -1
    assert values.max() <= 1
    assert values.min() < -0.9
    assert values.max() > 0.9


class TestAlphagoEvaluator(ConnectFourFixtures):
    def test_ongoing_game_is_valued_from_the_requested_player(self, connect_four: ConnectFour) -> None:
        evaluator = AlphagoEvaluator(ConstantCritic(obs_shape=OBS_SIZE, hidden_size=8))
        mover = connect_four.agent_selection
        other = next(agent for agent in connect_four.agents if agent != mover)
        assert evaluator.evaluate(connect_four, as_player=mover) == pytest.approx(MOVER_VALUE)
        assert evaluator.evaluate(connect_four, as_player=other) == pytest.approx(-MOVER_VALUE)

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_finished_game_is_scored_by_its_outcome(self, connect_four: ConnectFour) -> None:
        evaluator = AlphagoEvaluator(ConstantCritic(obs_shape=OBS_SIZE, hidden_size=8))
        connect_four.step(3)  # player_0 wins
        assert evaluator.evaluate(connect_four, as_player="player_0") == 1
        assert evaluator.evaluate(connect_four, as_player="player_1") == -1

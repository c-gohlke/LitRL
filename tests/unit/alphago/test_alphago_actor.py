import torch

from litrl.env.connect_four import ConnectFour
from litrl.model.alphago.actor import Actor
from litrl.model.alphago.agents import StochasticActor

OBS_SIZE = 6 * 7 * 2
N_ACTIONS = 7
PREFERRED_ACTION = 3


def actor_preferring(action: int) -> Actor:
    """Build an actor whose logits strongly favour one action, whatever the observation."""
    actor = Actor(obs_shape=OBS_SIZE, hidden_size=8, n_actions=N_ACTIONS)
    last_layer = actor.net[-1]
    assert isinstance(last_layer, torch.nn.Linear)
    with torch.no_grad():
        last_layer.weight.zero_()
        last_layer.bias.zero_()
        last_layer.bias[action] = 20
    return actor


class TestActor:
    def test_forward_returns_logits(self) -> None:
        actor = actor_preferring(PREFERRED_ACTION)
        out = actor(torch.zeros(OBS_SIZE))
        assert out[PREFERRED_ACTION] == 20
        assert torch.softmax(out, dim=-1)[PREFERRED_ACTION] > 0.99

    def test_cross_entropy_reaches_zero_for_confident_prediction(self) -> None:
        actor = actor_preferring(PREFERRED_ACTION)
        target = torch.zeros(1, N_ACTIONS)
        target[0, PREFERRED_ACTION] = 1
        loss = torch.nn.CrossEntropyLoss()(actor(torch.zeros(1, OBS_SIZE)), target)
        assert loss < 1e-3

    def test_greedy_action(self, connect_four: ConnectFour) -> None:
        action = actor_preferring(PREFERRED_ACTION).get_action(connect_four)
        assert isinstance(action, int)
        assert action == PREFERRED_ACTION

    def test_stochastic_actor_follows_policy(self, connect_four: ConnectFour) -> None:
        agent = StochasticActor(actor_preferring(PREFERRED_ACTION))
        actions = {agent.get_action(connect_four) for _ in range(50)}
        assert actions == {PREFERRED_ACTION}

    def test_building_a_stochastic_actor_leaves_the_random_stream_alone(self) -> None:
        actor = actor_preferring(PREFERRED_ACTION)  # building the network draws its initial weights
        torch.manual_seed(7)
        torch.rand(1)
        expected = torch.rand(1)

        torch.manual_seed(7)
        torch.rand(1)
        StochasticActor(actor)
        assert torch.equal(torch.rand(1), expected)

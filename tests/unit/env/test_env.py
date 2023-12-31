from conftest import ConnectFourFixtures

from litrl.env.connect_four import ConnectFour


class TestEnv(ConnectFourFixtures):
    def test_reproducibility(self, connect_four: ConnectFour) -> None:
        for _ in range(50):
            connect_four.reset(seed=123)
            action = connect_four.action_space(agent="player_0").sample()
            assert action == 0

        for _ in range(50):
            connect_four.reset(seed=124)
            action = connect_four.action_space(agent="player_0").sample()
            assert action == 6

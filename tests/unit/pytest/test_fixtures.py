import pytest

from litrl.env.connect_four import ConnectFour
from tests.fixtures.env.connect_four import ConnectFourFixtures


class TestConnectFourFixtures(ConnectFourFixtures):
    @pytest.mark.parametrize("connect_four", [None], indirect=True)
    def test_fixture(self, connect_four: ConnectFour) -> None:
        assert connect_four.unwrapped.agent_selection == "player_0"

    @pytest.mark.parametrize(
        "connect_four",
        [
            [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 2, 0, 0],
                [0, 0, 0, 1, 2, 0, 0],
                [0, 0, 0, 1, 2, 0, 0],
            ],
        ],
        indirect=True,
    )
    def test_fixture2(self, connect_four: ConnectFour) -> None:
        assert connect_four.unwrapped.agent_selection == "player_0"

    @pytest.mark.parametrize("connect_four", ["board34_p1"], indirect=True)
    def test_fixture4(self, connect_four: ConnectFour) -> None:
        assert connect_four.unwrapped.agent_selection == "player_1"

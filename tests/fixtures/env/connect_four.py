from collections.abc import Generator
from typing import cast

import pytest

from litrl import make_multiagent
from litrl.env.connect_four import Board, ConnectFour
from litrl.env.set_state import set_state

from .board import BoardFixtures


class ConnectFourFixtures(BoardFixtures):  # type: ignore[misc]
    @pytest.fixture()
    def connect_four(
        self,
        request: pytest.FixtureRequest,
    ) -> Generator[ConnectFour, None, None]:
        connect_four = make_multiagent(id="ConnectFour-v3")
        connect_four.reset(seed=123)
        board: Board | str | None = getattr(request, "param", None)
        if board is not None:
            if isinstance(board, str):
                board = cast(Board, request.getfixturevalue(argname=board))
            set_state(env=connect_four, board=board)
        yield connect_four
        connect_four.reset(seed=123)

    # @pytest.fixture()
    # def connect4_34_p0(
    #     self,
    #     connect_four: ConnectFour,
    #     board34_p0: Board,
    # ) -> Generator[ConnectFour, None, None]:
    #     set_state(connect_four, board34_p0)
    #     assert connect_four.unwrapped.agent_selection == "player_0"
    #     yield connect_four
    #     set_state(connect_four, board34_p0)

    # @pytest.fixture()
    # def connect4_34_full0(
    #     self,
    #     connect_four: ConnectFour,
    #     board34_p0: Board,
    # ) -> Generator[ConnectFour, None, None]:
    #     set_state(connect_four, board34_p0)
    #     assert connect_four.unwrapped.agent_selection == "player_0"
    #     yield connect_four
    #     set_state(connect_four, board34_p0)

    # @pytest.fixture()
    # def connect4_34_p1(
    #     self,
    #     connect_four: ConnectFour,
    #     board34_p1: Board,
    # ) -> Generator[ConnectFour, None, None]:
    #     set_state(connect_four, board34_p1)
    #     assert connect_four.unwrapped.agent_selection == "player_1"
    #     yield connect_four
    #     set_state(connect_four, board34_p1)

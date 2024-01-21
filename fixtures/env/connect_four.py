from collections import Counter
from collections.abc import Generator
from typing import cast

import pytest

from fixtures.env.board import BoardFixtures
from litrl import make_multiagent
from litrl.env.connect_four import Board, ConnectFour, flatten_board


def set_state(env: ConnectFour, board: Board) -> None:
    flat_board = flatten_board(board)
    env.unwrapped.board = flat_board

    # set the correct player turn
    counter = Counter(flat_board)
    if counter[1] > counter[2]:
        while env.unwrapped.agent_selection != "player_1":
            env.unwrapped.agent_selection = env.unwrapped._agent_selector.next()  # noqa:SLF001


class ConnectFourFixtures(BoardFixtures):
    @pytest.fixture()
    def connect_four(
        self,
        request: pytest.FixtureRequest,
    ) -> Generator[ConnectFour, None, None]:
        connect_four = make_multiagent(id="connect_four")
        connect_four.reset(seed=123)
        board: Board | str | None = getattr(request, "param", None)
        if board is not None:
            if isinstance(board, str):
                board = cast(Board, request.getfixturevalue(argname=board))
            set_state(env=connect_four, board=board)
        yield connect_four
        connect_four.reset(seed=123)

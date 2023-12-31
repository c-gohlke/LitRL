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

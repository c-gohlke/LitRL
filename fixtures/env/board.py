import pytest

from litrl.env.connect_four import Board


class BoardFixtures:
    @pytest.fixture()
    def board34_p0(self) -> Board:
        """Player 0 must place at column 3 to win."""
        return [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 2, 0, 0],
            [0, 0, 0, 1, 2, 0, 0],
            [0, 0, 0, 1, 2, 0, 0],
        ]

    @pytest.fixture()
    def board34_p1(self) -> Board:
        """Player 1 must place at column 4 to win."""
        return [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 2, 0, 0],
            [0, 0, 0, 1, 2, 0, 0],
            [1, 0, 0, 1, 2, 0, 0],
        ]

    @pytest.fixture()
    def board_fork_23_p0(self) -> Board:
        return [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [2, 0, 1, 1, 0, 0, 2],
        ]

    @pytest.fixture()
    def board_fork_23_p1(self) -> Board:
        return [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 1, 0, 0, 0],
            [1, 0, 2, 2, 0, 0, 0],
        ]

    @pytest.fixture()
    def board_block_fork_23_p0(self) -> Board:
        """Column 4 is winning for player 2."""
        return [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [1, 0, 2, 2, 0, 0, 1],
        ]

    @pytest.fixture()
    def board_block_fork_23_p1(self) -> Board:
        """Column 4 is winning for player 1."""
        return [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0],
            [2, 0, 1, 1, 0, 0, 2],
        ]

    @pytest.fixture()
    def full_board0_p0(self) -> Board:
        return [
            [2, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0],
            [2, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0],
            [2, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0],
        ]

    @pytest.fixture()
    def full_board0_p1(self) -> Board:
        return [
            [2, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0],
            [2, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0],
            [2, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 1],
        ]

    @pytest.fixture()
    def full_board2_p1(self) -> Board:
        return [
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 2, 0, 0, 0, 0],
            [0, 0, 2, 1, 0, 0, 0],
            [1, 0, 2, 2, 0, 0, 0],
            [1, 0, 1, 2, 0, 1, 0],
            [2, 1, 1, 2, 2, 1, 0],
        ]

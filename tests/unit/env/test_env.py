import numpy as np
import pytest

from litrl.env.connect_four import ConnectFour
from tests.fixtures.env.connect_four import ConnectFourFixtures


class TestEnv(ConnectFourFixtures):
    def test_copy(self, connect_four: ConnectFour) -> None:
        actions = [0, 1, 0, 1, 0, 1, 2]
        for action in actions:
            connect_four.step(action)
            new_env = connect_four.copy()
            assert len(connect_four.__dict__) == len(new_env.__dict__)
            for (og_key, og_val), (new_key, new_val) in zip(
                connect_four.__dict__.items(),
                new_env.__dict__.items(),
            ):
                assert og_key == new_key
                assert og_val == new_val
                # integers and None are singletons in python. strings are flyweights
                if og_val is not None and not isinstance(og_val, int) and not isinstance(og_val, str):
                    assert id(og_val) != id(new_val)

    def test_episode_steps_counts_moves(self, connect_four: ConnectFour) -> None:
        for expected_steps, action in enumerate([0, 1, 0, 1, 2], start=1):
            connect_four.step(action)
            assert connect_four.episode_steps == expected_steps
            assert connect_four.episode_steps == np.count_nonzero(connect_four.board)

    @pytest.mark.parametrize("connect_four", ["full_board0_p0"], indirect=True)
    def test_illegal_move_is_not_counted(self, connect_four: ConnectFour) -> None:
        steps = connect_four.episode_steps
        with pytest.raises(AssertionError, match="illegal move"):
            connect_four.step(0)  # column 0 is full
        assert connect_four.episode_steps == steps
        connect_four.step(1)
        assert connect_four.episode_steps == steps + 1

import numpy as np
import pytest

from litrl import make_multiagent
from litrl.env.connect_four import ConnectFour
from litrl.env.typing import PettingZooId


class TestEnv:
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


def test_copy_is_an_independent_game_at_the_same_position() -> None:
    env = make_multiagent(PettingZooId.CONNECT_FOUR)
    env.reset(seed=123)
    env.step(3)
    board, mover = list(env.board), env.agent_selection

    new_env = env.copy()
    assert new_env.board == board
    assert new_env.agent_selection == mover
    assert new_env.episode_steps == 1

    for action in (4, 3, 4, 3, 4, 3):  # the player who moved first wins the copy
        new_env.step(action)
    assert new_env.terminations[mover]
    assert new_env.rewards != env.rewards
    assert env.board == board
    assert env.agent_selection == mover
    assert env.episode_steps == 1
    assert not any(env.terminations.values())
    env.step(4)
    assert env.agent_selection != mover

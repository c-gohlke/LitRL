from gymnasium.spaces import Box, Discrete

from litrl import make

N_COLUMNS = 7
BOARD_SHAPE = (6, 7, 2)


def test_spaces_are_available_before_reset() -> None:
    """Models read the spaces to build their networks before they ever reset the env."""
    env = make("ConnectFour-v3")
    assert isinstance(env.action_space, Discrete)
    assert env.action_space.n == N_COLUMNS
    assert isinstance(env.observation_space, Box)
    assert env.observation_space.shape == BOARD_SHAPE


def test_spaces_are_the_same_after_reset() -> None:
    env = make("ConnectFour-v3")
    action_space, observation_space = env.action_space, env.observation_space
    for seed in range(4):  # the agent's seat is drawn at reset
        obs, _ = env.reset(seed=seed)
        assert env.action_space == action_space
        assert env.observation_space == observation_space
        assert obs.shape == BOARD_SHAPE

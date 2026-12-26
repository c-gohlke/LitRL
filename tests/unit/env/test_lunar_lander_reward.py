from litrl.env.make import make

CRASH_REWARD = -100


def test_a_crash_costs_the_env_s_own_penalty() -> None:
    env = make("LunarLander-v2")
    env.reset(seed=123)
    terminated = False
    while not terminated:
        _, reward, terminated, _, _ = env.step(0)  # falling with the engines off ends in a crash
    assert reward == CRASH_REWARD

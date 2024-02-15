from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from loguru import logger

from litrl.env.typing import MultiAgentEnv

if TYPE_CHECKING:
    from litrl.common.agent import Agent

EnvType = MultiAgentEnv[Any, Any, Any]


def evaluate(env: EnvType, agent_builders: dict[str, Callable[..., Agent[EnvType, int]]]) -> tuple[str, int]:
    env.reset()
    env.render()
    terminated, truncated = False, False
    while not (terminated or truncated):
        agent = agent_builders[env.agent_selection]()
        action = agent.get_action(env)
        env.step(action)
        _, reward, terminated, truncated, _ = env.last()

    if env.agent_selection == "player_1":
        reward = -reward  # return reward from player_0 perspective
    winner = "player_0" if reward == 1 else "player_1"
    env.close()
    logger.info(f"player {winner} won in {env.episode_steps} steps")
    return winner, env.episode_steps
